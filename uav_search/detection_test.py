import airsim
import time
import numpy as np
import warnings

import torch
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection

from uav_search.to_map_test import to_map_xyz

# Hyperparameters
detection_box_threshold = 0.3
detection_text_threshold = 0.7

def detection_test(processor, model, pil_image, depth_image, camera_info, camera_position, camera_orientation, object_name, return_details=False, box_threshold=None, text_threshold=None, max_candidates=1, color_hint=None, color_min_drop_m=None, color_ground_height=None, color_ground_tolerance_m=2, prompt_labels=None, max_extent_m=None) :
    device = next(model.parameters()).device
    warnings.filterwarnings("ignore")

    processor = processor
    model = model

    text_label = [prompt_labels or [object_name]]
    target_label = text_label[0][0].lower()

    time_start = time.time()

    inputs = processor(images=pil_image, text=text_label, return_tensors="pt").to(device)

    with torch.no_grad():
        outputs = model(**inputs)

    results = processor.post_process_grounded_object_detection(
        outputs,
        inputs.input_ids,
        threshold=detection_box_threshold if box_threshold is None else box_threshold,
        text_threshold=detection_text_threshold if text_threshold is None else text_threshold,
        target_sizes=[pil_image.size[::-1]]
    )
    
    time_end = time.time()    
    result = results[0]
    from uav_search.trace import emit, enabled
    if enabled():
        emit('target_dino', target=object_name, prompt_labels=text_label,
             box_threshold=detection_box_threshold if box_threshold is None else box_threshold,
             text_threshold=detection_text_threshold if text_threshold is None else text_threshold,
             boxes=result['boxes'].detach().cpu().numpy(), scores=result['scores'].detach().cpu().numpy(),
             labels=result.get('text_labels', result.get('labels')),
             raw_logits=outputs.logits.detach().cpu().numpy(), raw_boxes=outputs.pred_boxes.detach().cpu().numpy())

    labels = result["text_labels"] if "text_labels" in result else result["labels"]
    matched_indices = [i for i, label in enumerate(labels) if (
        bool(label.strip(' .')) if prompt_labels else label.lower().strip(' .') == target_label.lower().strip(' .'))]
    matched_indices.sort(key=lambda i: float(result["scores"][i]), reverse=True)
    detections = []
    height, width = depth_image.shape
    from uav_search.visual_candidates import color_regions, box_iou
    proposals = [{'box': result['boxes'][idx].detach().cpu().numpy().tolist(),
                  'confidence': float(result['scores'][idx]), 'proposal_source': 'grounding_dino',
                  'detector_phrase': labels[idx],
                  'priority': float(result['scores'][idx])} for idx in matched_indices]
    if return_details and color_hint:
        proposals.extend(color_regions(pil_image, color_hint))
    proposals.sort(key=lambda item: item['priority'], reverse=True)
    accepted_boxes = []
    for proposal in proposals:
        box = np.asarray(proposal['box'], dtype=float)
        box[[0, 2]] = np.clip(box[[0, 2]], 0, pil_image.width-1)
        box[[1, 3]] = np.clip(box[[1, 3]], 0, pil_image.height-1)
        if not np.isfinite(box).all() or box[2]-box[0] < 2 or box[3]-box[1] < 2:
            continue
        if any(box_iou(box, previous) > .45 for previous in accepted_boxes):
            continue
        center_x, center_y = (box[0]+box[2])/2, (box[1]+box[3])/2
        u = int(np.clip(center_x * width / pil_image.width, 0, width-1))
        v = int(np.clip(center_y * height / pil_image.height, 0, height-1))
        patch = depth_image[max(0,v-1):v+2, max(0,u-1):u+2]
        valid = patch[np.isfinite(patch) & (patch > 0) & (patch < 250)]
        if not valid.size:
            continue
        depth = float(np.median(valid))
        point = to_map_xyz(v, u, depth, depth_image.shape, camera_info, camera_position, camera_orientation)
        if (proposal['proposal_source'] == 'language_color_region' and color_min_drop_m is not None
            and point[2]-camera_position.z_val < color_min_drop_m):
            continue
        if (proposal['proposal_source'] == 'language_color_region' and color_ground_height is not None
            and point[2] < color_ground_height-color_ground_tolerance_m):
            continue
        from uav_search.visual_candidates import apparent_box_extent
        extent=apparent_box_extent(box,pil_image.size,depth,camera_info)
        if max_extent_m and max(extent)>max_extent_m:
            continue
        accepted_boxes.append(box)
        detections.append(dict(proposal, point=point.tolist(), box=box.tolist(), label=object_name,
            extent_m=extent))
        if len(detections) >= max_candidates:
            break
    emit('target_grounding', target=object_name, detections=detections,
         camera_position=camera_position, camera_orientation=camera_orientation, fov=camera_info)
    if return_details:
        return detections if max_candidates > 1 else (detections[0] if detections else None)
    return np.array(detections[0]['point']) if detections else None
