"""Language color cues propose small regions; only the VLM can confirm a target."""
import numpy as np


def apparent_box_extent(box, image_size, planar_depth, horizontal_fov):
    """Sensor-plane span in metres, using actual depth and angular resolution."""
    width, _ = image_size
    metres_per_pixel = 2*float(planar_depth)*np.tan(np.radians(horizontal_fov)/2)/width
    return [(box[2]-box[0])*metres_per_pixel,(box[3]-box[1])*metres_per_pixel]
from skimage.measure import label, regionprops
from skimage.morphology import binary_closing


def yellow_mask(image):
    hsv = np.asarray(image.convert('HSV'))
    return ((hsv[..., 0] >= 25) & (hsv[..., 0] <= 50)
            & (hsv[..., 1] >= 55) & (hsv[..., 2] >= 150))


def color_regions(image, hint):
    if hint not in ('yellow','green'):
        return []
    if hint=='green':
        hsv=np.asarray(image.convert('HSV'))
        mask=((hsv[...,0]>=35)&(hsv[...,0]<=170)&(hsv[...,1]>=40)
              &(hsv[...,2]>=25)&(hsv[...,2]<=190))
    else:
        mask=yellow_mask(image)
    mask = binary_closing(mask, footprint=np.ones((3, 3)))
    candidates = []
    for region in regionprops(label(mask)):
        y1, x1, y2, x2 = region.bbox
        if (not 8 <= region.area <= image.width*image.height*.04
            or min(x2-x1, y2-y1) < 2
            or (hint=='yellow' and region.axis_major_length/max(region.axis_minor_length, 1) < 1.2)):
            continue
        support = float(region.extent * min(1, region.area/50))
        # The described color may occupy only a stripe on a mostly white object.
        # Include enough native-resolution context to expose its complete shape.
        padding = (max(4,min(16,round(max(x2-x1,y2-y1)*.2))) if hint=='green'
                   else max(8, min(48, round(max(x2-x1, y2-y1)*1.75))))
        candidates.append({'box': [max(0, x1-padding), max(0, y1-padding),
                                    min(image.width-1, x2+padding), min(image.height-1, y2+padding)],
            'confidence': 0., 'proposal_source': 'language_color_region',
            'color_support': support, 'color_hint':hint,'priority': .3+.6*support})
    return sorted(candidates, key=lambda item: item['priority'], reverse=True)[:(256 if hint=='green' else 8)]


def box_iou(a, b):
    overlap = max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))
    area = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1])
    return overlap/max(area-overlap, 1e-6)


def visible_ground_height(depth, position, orientation, fov=90):
    """Estimate lower visible terrain from measured depth, without scene metadata."""
    from uav_search.to_map_numpy import depth_image_to_world_points
    sampled = depth[::4, ::4]
    points = depth_image_to_world_points(sampled, fov, position, orientation)
    valid = (np.isfinite(sampled) & (sampled > 0) & (sampled < 80)).ravel()
    below = points[valid, 2]
    below = below[below > position.z_val+5]
    return float(np.quantile(below, .9)) if len(below) >= 20 else None
