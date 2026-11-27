import numpy as np
import airsim
from PIL import Image

from uav_search.visual_tracking import depth_wall_support, project_visual_candidate


def test_observation_keeps_oblique_range_instead_of_flying_over_lid():
    from uav_search.visual_tracking import observation_heading
    point=[0,0,-7]
    assert observation_heading(np.array([-30,0,-27]),point,20)[2]=='approach'
    heading,yaw,mode=observation_heading(np.array([-20,0,-27]),point,20)
    assert (heading,yaw,mode)==(90,-90,'orbit')
    heading,yaw,mode=observation_heading(np.array([-5,0,-27]),point,20)
    assert (heading,yaw,mode)==(180,-180,'backoff')


def test_reference_confirmation_moves_real_baseline_along_viewing_ray():
    from uav_search.visual_tracking import reference_observation_goals
    point=np.array([0,0,-7.]);reference=np.array([-20,0,-27.])
    goals=reference_observation_goals(point,reference)
    np.testing.assert_allclose(np.linalg.norm(np.array(goals[0])-reference),9)
    np.testing.assert_allclose(np.cross(np.array(goals[0])-point,reference-point),[0,0,0],atol=1e-10)
    for goal in goals[1:]:
        np.testing.assert_allclose(np.linalg.norm(np.array(goal)-reference),9)


def test_camera_reference_world_orientation_is_preserved_after_body_rotation():
    from scipy.spatial.transform import Rotation
    from uav_search.visual_tracking import relative_camera_orientation
    body=airsim.to_quaternion(.2,.1,1.1);world=airsim.to_quaternion(-.7,.05,-.3)
    relative=relative_camera_orientation(body,world)
    matrix=lambda q: Rotation.from_quat([q.x_val,q.y_val,q.z_val,q.w_val]).as_matrix()
    np.testing.assert_allclose(matrix(body)@matrix(relative),matrix(world),atol=1e-6)


def test_structural_observation_enlarges_candidate_then_changes_position():
    from uav_search.visual_tracking import reference_observation_goals
    point=np.array([0.,0.,-7.]);reference=np.array([-30.,0.,-27.])
    goals=np.array(reference_observation_goals(point,reference,offsets=[18,9]))
    np.testing.assert_allclose(np.linalg.norm(goals[:2]-reference,axis=1),[18,9])
    for goal in goals[:2]:
        np.testing.assert_allclose(np.cross(goal-point,reference-point),[0,0,0],atol=1e-10)
    np.testing.assert_allclose(np.linalg.norm(goals[2:]-goals[0],axis=1),[9,9])
    close_goals=reference_observation_goals(point,point+[-10,0,0],offsets=[18,9])
    assert all(np.linalg.norm(np.asarray(g)-point)>=8 for g in close_goals)
    observation_only=reference_observation_goals(point,reference,offsets=[18,9],include_lateral=False)
    assert len(observation_only)==2
    np.testing.assert_allclose(np.linalg.norm(np.asarray(observation_only[0])-observation_only[1]),9)


def test_descent_is_blocked_by_roof_above_the_planned_endpoint():
    from uav_search.visual_tracking import descent_column_clearance
    assert descent_column_clearance(np.full((64,64),30.),15)[1]
    assert not descent_column_clearance(np.full((64,64),10.),15)[1]
    assert not descent_column_clearance(np.full((64,64),np.nan),15)[1]


def test_depth_normals_distinguish_vertical_walls_and_horizontal_panels():
    image=Image.new('RGB',(100,100),(0,150,80))
    depth=np.full((64,64),10.)
    wall=depth_wall_support(image,[20,20,80,80],depth,90,
        airsim.Vector3r(),airsim.Quaternionr(),[10,0,0])
    assert wall['supported'] and wall['vertical_fraction']>.99
    panel=depth_wall_support(image,[20,20,80,80],depth,90,
        airsim.Vector3r(0,0,-10),airsim.to_quaternion(-np.pi/2,0,0),[0,0,0])
    assert panel['clearly_without_walls'] and not panel['supported']


def test_tracking_reprojects_visual_estimate_and_retains_intrinsic_size():
    result=project_visual_candidate([10,0,0],[2,2],.4,(100,100),np.full((64,64),10.),90,
        airsim.Vector3r(),airsim.Quaternionr(),'Dumpster')
    np.testing.assert_allclose(result['box'],[43,43,57,57])
    np.testing.assert_allclose(result['point'],[10,0,0])
    assert result['tracking_extent_m']==[2,2]
    assert result['proposal_source']=='visual_memory_projection'


def test_tracking_respects_camera_rotation_and_occlusion():
    kwargs=dict(extent=[2,2],confidence=.4,image_size=(100,100),fov=90,
                position=airsim.Vector3r(),orientation=airsim.to_quaternion(0,0,np.pi/2),label='Dumpster')
    result=project_visual_candidate([0,10,0],depth=np.full((64,64),10.),**kwargs)
    assert result is not None
    np.testing.assert_allclose(np.mean(np.reshape(result['box'],(2,2)),axis=0),[50,50],atol=1e-6)
    assert project_visual_candidate([0,10,0],depth=np.ones((64,64)),**kwargs) is None
    assert project_visual_candidate([0,-10,0],depth=np.full((64,64),10.),**kwargs) is None
