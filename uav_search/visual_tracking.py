"""Reobserve visual hypotheses and verify walls from real RGB-D geometry."""
import numpy as np
import airsim
from scipy.ndimage import binary_erosion
from PIL import Image

from uav_search.to_map_numpy import depth_image_to_world_points
from uav_search.to_map_test import to_map_xyz
from uav_search.visual_candidates import apparent_box_extent


def observation_heading(position, point, standoff):
    delta=np.asarray(point)-position
    distance=float(np.linalg.norm(delta[:2]))
    bearing=float(np.degrees(np.arctan2(delta[1],delta[0])))
    if distance<standoff*.75:
        return bearing+180,-180,'backoff'
    if distance<standoff*1.25:
        return bearing+90,-90,'orbit'
    return bearing,0,'approach'


def reference_observation_goals(point, reference, offset=9, offsets=None, include_lateral=True):
    point,reference=np.asarray(point,dtype=float),np.asarray(reference,dtype=float)
    ray=reference-point
    distance=np.linalg.norm(ray)
    distances = offsets if offsets is not None else [offset]
    closer = [reference-ray/max(distance,1e-6)*min(float(step),max(0,distance-8))
              for step in distances]
    tangent=np.array([-ray[1],ray[0],0.])
    tangent/=max(np.linalg.norm(tangent),1e-6)
    anchor = closer[0] if offsets is not None else reference
    return [p.tolist() for p in closer]+([(anchor+tangent*9).tolist(),(anchor-tangent*9).tolist()] if include_lateral else [])


def descent_column_clearance(depth, required, margin=1.5):
    h,w=depth.shape
    patch=depth[max(0,h//2-4):h//2+5,max(0,w//2-4):w//2+5]
    valid=patch[np.isfinite(patch)&(patch>0)]
    clearance=float(np.min(valid)) if valid.size else 0.
    return clearance,bool(valid.size>=patch.size*.8 and clearance>=max(0,required)+margin)


def relative_camera_orientation(body, world):
    b=np.array([body.w_val,-body.x_val,-body.y_val,-body.z_val],dtype=float)
    b/=np.dot(b,b)
    aw,ax,ay,az=b
    bw,bx,by,bz=world.w_val,world.x_val,world.y_val,world.z_val
    return airsim.Quaternionr(float(aw*bx+ax*bw+ay*bz-az*by),
        float(aw*by-ax*bz+ay*bw+az*bx),float(aw*bz+ax*by-ay*bx+az*bw),
        float(aw*bw-ax*bx-ay*by-az*bz))


def depth_wall_support(image, box, depth, fov, position, orientation, point):
    h,w=depth.shape
    iw,ih=image.size
    hsv=np.asarray(image.convert('HSV').resize((w,h),Image.Resampling.NEAREST))
    points=depth_image_to_world_points(depth,fov,position,orientation).reshape(h,w,3)
    dx=points[1:-1,2:]-points[1:-1,:-2]
    dy=points[2:,1:-1]-points[:-2,1:-1]
    normal=np.cross(dx,dy)
    length=np.linalg.norm(normal,axis=2)
    nz=np.abs(normal[:,:,2])/np.maximum(length,1e-12)
    roi=np.zeros((h,w),bool)
    x1,y1,x2,y2=box
    roi[max(0,int(y1*h/ih)):min(h,int(y2*h/ih)+1),
        max(0,int(x1*w/iw)):min(w,int(x2*w/iw)+1)]=True
    color=(hsv[:,:,0]>=35)&(hsv[:,:,0]<=170)&(hsv[:,:,1]>=25)&(hsv[:,:,2]>=25)
    mask=binary_erosion(roi&color,iterations=1)[1:-1,1:-1]
    mask &= (np.linalg.norm(dx,axis=2)<2)&(np.linalg.norm(dy,axis=2)<2)&(length>1e-5)&np.isfinite(nz)
    mask &= np.linalg.norm(points[1:-1,1:-1]-np.asarray(point),axis=2)<=6
    values=nz[mask]
    count=int(len(values))
    vertical=int(np.count_nonzero(values<.45))
    fraction=vertical/max(count,1)
    return {'supported':bool(count>=3 and vertical>=3 and fraction>=.2),
            'clearly_without_walls':bool(count>=20 and fraction<.1),
            'valid_pixels':count,'vertical_pixels':vertical,'vertical_fraction':fraction,
            'method':'Eroded green/teal surface pixels; real world-space depth normals; abs(normal_z)<0.45'}


def project_visual_candidate(point, extent, confidence, image_size, depth, fov,
                             position, orientation, label, max_extent=6):
    qw,qx,qy,qz=orientation.w_val,orientation.x_val,orientation.y_val,orientation.z_val
    rotation=np.array([
        [1-2*qy*qy-2*qz*qz,2*qx*qy-2*qz*qw,2*qx*qz+2*qy*qw],
        [2*qx*qy+2*qz*qw,1-2*qx*qx-2*qz*qz,2*qy*qz-2*qx*qw],
        [2*qx*qz-2*qy*qw,2*qy*qz+2*qx*qw,1-2*qx*qx-2*qy*qy]])
    camera=rotation.T@(np.asarray(point)-position.to_numpy_array())
    if not np.isfinite(camera).all() or camera[0]<=.1:
        return None
    width,height=image_size
    focal=width/(2*np.tan(np.radians(fov)/2))
    u=focal*camera[1]/camera[0]+width/2
    v=focal*camera[2]/camera[0]+height/2
    if not (0<=u<width and 0<=v<height):
        return None
    dh,dw=depth.shape
    du,dv=int(u*dw/width),int(v*dh/height)
    patch=depth[max(0,dv-1):dv+2,max(0,du-1):du+2]
    valid=patch[np.isfinite(patch)&(patch>0)&(patch<150)]
    if not valid.size:
        return None
    observed=float(np.median(valid))
    error=abs(observed-camera[0])
    if error>2:
        return None
    intrinsic=np.asarray(extent if extent is not None else [3,3],dtype=float)
    padding=min(1.4,max_extent/max(float(intrinsic.max()),1e-6))
    pixel_span=intrinsic*padding*focal/camera[0]
    box=[max(0,float(u-pixel_span[0]/2)),max(0,float(v-pixel_span[1]/2)),
         min(width,float(u+pixel_span[0]/2)),min(height,float(v+pixel_span[1]/2))]
    if min(box[2]-box[0],box[3]-box[1])<3:
        return None
    grounded=to_map_xyz(dv,du,observed,depth.shape,fov,position,orientation)
    return {'box':box,'point':grounded.tolist(),'confidence':float(confidence),'label':label,
            'proposal_source':'visual_memory_projection','tracking_extent_m':intrinsic.tolist(),
            'extent_m':apparent_box_extent(box,image_size,observed,fov),
            'tracking_reference_point':list(point),'tracking_depth_error_m':float(error)}
