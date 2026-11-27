"""Offline replay of saved module boundaries; no simulator or API requests."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import airsim
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecNormalize

from uav_search import config
from uav_search.action_model_inputs_test import map_input_preparation
from uav_search.map_updating_numpy import map_update
from uav_search.multiprocess_s import MockVecEnv, OBSERVATION_SPACE, ACTION_SPACE


def restore(root, value):
    if isinstance(value, dict):
        if 'artifact' in value:
            path = root / value['artifact']
            if 'shape' in value:
                with np.load(path) as bundle:
                    return bundle['data']
            return path.read_bytes()
        return {k: restore(root, v) for k, v in value.items()}
    if isinstance(value, list):
        return [restore(root, v) for v in value]
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    trace = args.directory.resolve() / 'trace'
    events = [json.loads(line) for stream in trace.glob('events_*.jsonl') for line in stream.read_text().splitlines()]
    events.sort(key=lambda e: e['time'])
    commits = {}
    attraction = np.zeros((40, 40, 10, 2), dtype=np.float32)
    attraction[..., 1] = -1
    exploration = np.zeros((40, 40, 10), dtype=np.float32)
    for event in (e for e in events if e['kind'] == 'map_commit'):
        data = restore(trace, event)
        if data['map_mode'] != 'raycast':
            raise ValueError('This replay supports raycast commits only')
        attraction, exploration, _ = map_update(attraction, exploration, data['prepared_masks'],
            data['attraction_scores'], airsim.Vector3r.from_msgpack(data['start_position']), data['depth'],
            data['fov'], airsim.Vector3r.from_msgpack(data['camera_position']),
            airsim.Quaternionr.from_msgpack(data['camera_orientation']))
        np.testing.assert_array_equal(attraction, data['attraction'])
        np.testing.assert_array_equal(exploration, data['exploration'])
        commits[data['version']] = data
    torch.set_num_threads(2)
    policy = PPO.load(config.ACTION_MODEL_PATH, device='cpu')
    normalizer = VecNormalize.load(config.STATS_PATH, MockVecEnv(OBSERVATION_SPACE, ACTION_SPACE))
    normalizer.training = False
    normalizer.norm_reward = False
    decisions = []
    probability_vectors = 0
    for event in (e for e in events if e['kind'] == 'policy_decision'):
        data = restore(trace, event)
        maps = commits[data['map_version']]
        np.testing.assert_array_equal(data['shared_attraction'], maps['attraction'])
        np.testing.assert_array_equal(data['shared_exploration'], maps['exploration'])
        crop = map_input_preparation(data['shared_attraction'], data['shared_exploration'], data['shared_obstacle'], data['pose'])
        normalized = normalizer.normalize_obs(crop)
        for key in crop:
            np.testing.assert_array_equal(crop[key], data['crop'][key])
            np.testing.assert_array_equal(normalized[key], data['normalized'][key])
        action, _ = policy.predict(normalized, deterministic=True)
        assert int(action) == data['proposed_action']
        if data['probabilities'] is not None:
            tensor, _ = policy.policy.obs_to_tensor(normalized)
            with torch.no_grad():
                probabilities = policy.policy.get_distribution(tensor).distribution.probs.cpu().numpy()[0]
            np.testing.assert_allclose(probabilities, data['probabilities'], rtol=1e-6, atol=1e-7)
            probability_vectors += 1
        expected_method = ['moveToPosition', 'rotateToYaw', 'rotateToYaw', 'rotateToYaw', 'moveToZ', 'moveToZ'][data['selected_action']]
        next_motion = next(e for e in events if e['pid'] == event['pid'] and e['time'] > event['time']
                           and e['kind'] == 'rpc_request' and e['method'] in {'moveToPosition','rotateToYaw','moveToZ'})
        assert next_motion['method'] == expected_method
        decisions.append({'step': data['step'], 'map_version': data['map_version'],
            'ppo_action_replayed': int(action), 'actual_action': data['selected_action'],
            'source': data['source'], 'flight_rpc_id': next_motion['id'], 'passed': True})
    result = {'passed': bool(commits and decisions), 'map_commits_replayed': len(commits),
        'policy_decisions_replayed': len(decisions),
        'probability_vectors_replayed': probability_vectors,
        'checks': ['Map updates replayed exactly from masks, scores, depth and camera geometry',
                   'Action worker received the committed semantic map version without changes',
                   'Map crops and VecNormalize inputs reproduced exactly',
                   'Released PPO actions reproduced from saved inputs; recorded probability vectors checked where available',
                   'Selected actions correspond to the next actual flight RPC'],
        'decisions': decisions, 'network_or_simulator_requests': 0}
    (trace / 'replay_validation.json').write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print(json.dumps({k:v for k,v in result.items() if k != 'decisions'}, indent=2))


if __name__ == '__main__':
    main()
