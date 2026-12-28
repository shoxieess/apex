"""APEX single-label localizer and Qwen/DINO/SAM mapping with per-view provenance."""

import asyncio
import math
from dataclasses import replace

import airsim
import numpy as np
import torch
from torch.nn.functional import adaptive_max_pool3d

from uav_search.action_model_inputs_test import _crop_rotate_and_pad
from uav_search.api_test import parse_object_scores
from uav_search.fleet_memory import CELL_M, SHAPE, FleetMemory
from uav_search.fleet_search import Inference
from uav_search.map_updating_numpy import map_update_simple
from uav_search.policy_runtime import policy_inputs
from uav_search.to_map_test import to_map_xyz


def project_best(result, frame, label):
    labels = result['text_labels'] if 'text_labels' in result else result['labels']
    matches = [i for i, l in enumerate(labels) if l.lower() == label.lower()]
    if not matches:
        return None
    idx = max(matches, key=lambda i: float(result['scores'][i]))
    box = result['boxes'][idx]
    u, v = ((box[:2] + box[2:]) / 2).int().tolist()
    view = frame.target
    if frame.rgb.size != (512, 512) or view.depth.shape != (256, 256):
        raise ValueError('Original APEX requires 2:1 RGB and depth')
    if not (0 <= u < 512 and 0 <= v < 512):
        return None
    depth = view.depth[v // 2, u // 2]
    if not np.isfinite(depth) or depth <= 0:
        return None
    point = to_map_xyz(v, u, depth, (512, 512), view.fov, view.position, view.orientation)
    return {
        'point_ned': point.tolist(),
        'confidence': float(result['scores'][idx]),
        'label': label,
        'center': [u, v],
        'depth': float(depth),
        'uav': frame.uav_id,
        'frame': frame.key,
    }


class ApexInference(Inference):
    def __init__(self):
        super().__init__('cuda', 'cuda')
        self.target_models = self.dino('cuda')
        from transformers import SamModel, SamProcessor

        from uav_search.config import SAM_MODEL_DIR

        self.semantic_models = (
            *self.target_models,
            SamProcessor.from_pretrained(SAM_MODEL_DIR, local_files_only=True),
            SamModel.from_pretrained(SAM_MODEL_DIR, local_files_only=True).to('cuda').eval(),
        )

    @torch.no_grad()
    def locate(self, frames, label):
        proc, model = self.target_models
        for frame in sorted(frames.values(), key=lambda f: f.sim_time_ns):
            inputs = proc(images=frame.rgb, text=[[label]], return_tensors='pt').to('cuda')
            out = model(**inputs)
            result = proc.post_process_grounded_object_detection(
                out, inputs.input_ids, threshold=0.3, text_threshold=0.7, target_sizes=[frame.rgb.size[::-1]]
            )[0]
            hit = project_best(result, frame, label)
            if hit:
                return hit
        return None


class SemanticMap:
    def __init__(self, task):
        self.memory = FleetMemory(task)
        self.exploration = np.zeros(SHAPE, np.float32)
        self.views = []

    async def commit(self, detector, task, frames, sources, clock):
        descriptions = await asyncio.gather(
            *(asyncio.to_thread(detector.describe, f, task) for f in frames.values())
        )
        records = []
        for (name, f), desc in zip(frames.items(), descriptions, strict=True):
            if not desc.get('success'):
                raise RuntimeError('Qwen mapping failed: ' + desc.get('error_kind', 'unknown'))
            labels, _ = parse_object_scores(desc['response'])
            masks, scores = detector.semantics(f, task, desc)
            view = f.target
            ori = math.floor((45 - f.yaw_deg) / 90) % 4
            ids = np.full(SHAPE, -1, np.int32)
            # Run the upstream voxel voting and depth update on a separate layer for each view.
            # Minimum-depth fusion below is equivalent to incremental updates and allows removal.
            layer, self.exploration, _ = map_update_simple(
                np.full((*SHAPE, 2), -1.0, np.float32),
                self.exploration,
                masks,
                scores,
                airsim.Vector3r(*(self.memory.origin + [100, 100, 25]).tolist()),
                view.depth,
                view.fov,
                view.position,
                view.orientation,
                ori,
                winner_ids=ids,
            )
            self.memory.update_geometry(task.key, replace(f, captured_at=clock))
            self.views.append((sources[name], name, f.key, layer, ids, labels))
            records.append(
                {
                    'view': f.key,
                    'source': sources[name],
                    'uav': name,
                    'labels': desc['response'],
                    'voxels': int((ids >= 0).sum()),
                }
            )
        return records

    def inputs(self, frames, actor, clock, exclude=None):
        base = self.memory.snapshot(None, clock)
        attr = np.zeros((*SHAPE, 2), np.float32)
        attr[..., 1] = np.inf
        owners = np.zeros(SHAPE, np.int32)
        for code, (key, _, _, layer, ids, _) in enumerate(self.views, 1):
            if exclude is not None and key == exclude:
                continue
            take = (ids >= 0) & (layer[..., 1] < attr[..., 1])
            attr[take] = layer[take]
            owners[take] = code
        snap = replace(base, attraction=attr, explored=self.exploration)

        def winners(channel, codes):
            values = torch.tensor(np.ascontiguousarray(channel), dtype=torch.float32)
            _, idx = adaptive_max_pool3d(values[None], (2, 5, 5), return_indices=True)
            return {int(i) for i in idx.flatten().tolist() if codes.ravel()[i]}

        zyx = owners.transpose(2, 0, 1)
        global_idx = winners(attr[..., 0].transpose(2, 0, 1), zyx)
        clues = []
        for idx in sorted(global_idx):
            z, x, y = np.unravel_index(idx, zyx.shape)
            cell = (int(x), int(y), int(z))
            key, name, obs, _, ids, labels = self.views[owners[cell] - 1]
            clues.append(
                {
                    'source': key,
                    'view': obs,
                    'uav_id': name,
                    'label': labels[ids[cell]],
                    'point_ned': (self.memory.origin + (np.array(cell) + 0.5) * CELL_M).tolist(),
                    'confidence': float(attr[cell + (0,)]),
                }
            )
        inputs, peers = {}, {}
        for n, f in frames.items():
            inp = policy_inputs(self.memory, snap, f)
            inputs[n] = {k: np.ascontiguousarray(v) for k, v in inp.items()}
            inputs[n]['peer_direction'] = actor.peer_direction(n, f, clues)
            crop = _crop_rotate_and_pad(
                owners,
                self.memory.grid(f.position),
                (20, 20, 10),
                0,
                math.floor((45 - f.yaw_deg) / 90) % 4,
            ).transpose(2, 0, 1)
            keys = {int(zyx.ravel()[j]) for j in global_idx}
            keys.update(int(crop.ravel()[j]) for j in winners(inputs[n]['attraction_map_input'], crop))
            peers[n] = [
                self.views[i - 1][0]
                for i in sorted(keys)
                if self.views[i - 1][1] != n and self.views[i - 1][0]
            ]
        return snap, inputs, peers, clues
