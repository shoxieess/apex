"""Propose image regions from the current camera, never simulator annotations.

These are observation hypotheses. Only the separate appearance verifier and
distinct observing positions may confirm a target.
"""
import base64
import io
import json
import os
from concurrent.futures import ThreadPoolExecutor

import httpx
import numpy as np

from uav_search.trace import http_post, emit
from uav_search.to_map_test import to_map_xyz


def parse_regions(content, image_size):
    if not isinstance(content, str):
        raise ValueError('Expected a JSON string')
    data = json.loads(content)
    items = data.get('candidates') if isinstance(data, dict) else ([] if data == [] else None)
    if not isinstance(items, list):
        raise ValueError('Expected candidates array')
    width, height = image_size
    regions = []
    for item in items[:3]:
        if isinstance(item,list) and len(item)==1:
            item = item[0]
        if not isinstance(item,dict):
            continue
        try:
            box = np.asarray(item.get('box_1000'), dtype=float)
            score = float(item.get('confidence', 0))
        except (TypeError,ValueError):
            continue
        if box.shape != (4,) or not np.isfinite(box).all() or not np.isfinite(score):
            continue
        if not (0 <= score <= 1 and (box >= 0).all() and (box <= 1000).all()):
            continue
        box *= [width/1000, height/1000, width/1000, height/1000]
        if box[2]-box[0] < 3 or box[3]-box[1] < 3 or score < .35:
            continue
        regions.append({'box': box.tolist(), 'confidence': score,
                        'proposal_source': 'vlm_image_region',
                        'proposal_reason': str(item.get('reason', ''))})
    return regions


def _locate_single(image, description):
    buffer = io.BytesIO()
    image.save(buffer, format='PNG')
    encoded = base64.b64encode(buffer.getvalue()).decode()
    response = http_post(os.environ['QWEN_BASE_URL'].rstrip('/')+'/chat/completions',
        headers={'Authorization': 'Bearer '+os.environ['DASHSCOPE_API_KEY']},
        json={'model': os.environ['QWEN_MODEL'], 'enable_thinking': False, 'temperature': 0,
              'max_tokens': 600, 'response_format': {'type': 'json_object'}, 'messages': [
                  {'role': 'system', 'content':
                   'Inspect the actual aerial image and propose up to 3 visible objects that might match the target. '
                   'This is a region proposal, NOT target confirmation. If no plausible object is visible, return an empty list. '
                   'Give a tight box around the object itself, not an entire building or scene. '
                   'For small objects inspect the whole image carefully. Do not invent hidden objects or coordinates. '
                   'Propose plausible objects even when small details are unresolved: a separate verifier will decide. '
                   'For a container, prioritize solid box volume with sides and a separate lid. '
                   'Do not require wheels or hinges to be resolved from above, or an exact lid brightness under illumination. '
                   'Boxes use normalized image coordinates from 0 to 1000: [left, top, right, bottom]. '
                   'Return exactly one JSON object: {"candidates":[{"box_1000":[100,200,300,400],'
                   '"confidence":0.7,"reason":"observed appearance and uncertainty"}]}.'},
                  {'role': 'user', 'content': [
                      {'type':'text','text':'Find visible plausible candidates for this exact description: '+description},
                      {'type':'image_url','image_url':{'url':'data:image/png;base64,'+encoded}}]}]},
        timeout=httpx.Timeout(15, connect=10))
    response.raise_for_status()
    try:
        content = response.json()['choices'][0]['message']['content']
    except (KeyError,IndexError,TypeError) as exc:
        raise ValueError('Invalid localization response envelope') from exc
    regions = parse_regions(content, image.size)
    emit('vlm_region_proposals', regions=regions, raw_response=content,
         image_size=list(image.size), description=description)
    return regions


def image_views(image):
    """Full context plus overlapping quadrants, independent of scene contents."""
    width, height = image.size
    tw, th = int(np.ceil(width*.6)), int(np.ceil(height*.6))
    return [(image, 0, 0)] + [(image.crop((x,y,x+tw,y+th)), x, y)
        for y in (0,height-th) for x in (0,width-tw)]


def merge_regions(parts):
    regions = []
    for candidates,x,y in parts:
        for candidate in candidates:
            item = dict(candidate)
            item['box'] = (np.asarray(item['box'])+[x,y,x,y]).tolist()
            regions.append(item)
    kept = []
    for item in sorted(regions,key=lambda r:r['confidence'],reverse=True):
        box = np.array(item['box'])
        duplicate = False
        for old in kept:
            other = np.array(old['box'])
            inter = np.maximum(0,np.minimum(box[2:],other[2:])-np.maximum(box[:2],other[:2])).prod()
            union = np.prod(box[2:]-box[:2])+np.prod(other[2:]-other[:2])-inter
            if inter/max(union,1e-9)>.4:
                duplicate = True
                break
        if not duplicate:
            kept.append(item)
    return kept[:6]


def locate_regions(image, description, multiscale=False):
    if not multiscale:
        return _locate_single(image,description)
    def inspect(view):
        crop,x,y = view
        try:
            regions = _locate_single(crop,description)
        except (httpx.HTTPError,ValueError,KeyError) as exc:
            if isinstance(exc,httpx.HTTPStatusError) and exc.response.status_code in (401,403):
                raise
            emit('vlm_tile_unavailable',offset=[x,y],image_size=list(crop.size),error_type=type(exc).__name__)
            regions = []
        return regions,x,y
    with ThreadPoolExecutor(max_workers=5) as pool:
        parts = list(pool.map(inspect,image_views(image)))
    regions = merge_regions(parts)
    emit('vlm_multiscale_regions',tile_offsets=[[x,y] for _,x,y in parts],
         image_size=list(image.size),regions=regions)
    return regions


def ground_regions(regions, image_size, depth, fov, position, orientation, object_name):
    width, height = image_size
    dh, dw = depth.shape
    grounded = []
    for region in regions:
        x1, y1, x2, y2 = region['box']
        u = int(np.clip((x1+x2)/2*dw/width, 0, dw-1))
        v = int(np.clip((y1+y2)/2*dh/height, 0, dh-1))
        patch = depth[max(0,v-1):v+2, max(0,u-1):u+2]
        valid = patch[np.isfinite(patch) & (patch > 0) & (patch < 150)]
        if not valid.size:
            continue
        planar_depth=float(np.median(valid))
        point = to_map_xyz(v, u, planar_depth, depth.shape, fov, position, orientation)
        from uav_search.visual_candidates import apparent_box_extent
        grounded.append(dict(region, point=point.tolist(), label=object_name,
            extent_m=apparent_box_extent(region['box'],image_size,planar_depth,fov)))
    emit('vlm_region_grounding', candidates=grounded, camera_position=position,
         camera_orientation=orientation, fov=fov)
    return grounded
