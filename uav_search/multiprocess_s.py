import multiprocessing
import subprocess
import time
import signal
import json
import datetime
import os
import airsim
import numpy as np
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection, SamModel, SamProcessor
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecNormalize
from gymnasium import spaces

from uav_search.airsim_utils import get_images
from uav_search.grounded_sam_test import grounded_sam
from uav_search.map_updating_numpy import add_masks, downsample_masks, map_update_simple
from uav_search.detection_test import detection_test
from uav_search.action_model_inputs_test import obstacle_update, map_input_preparation

from uav_search.config import DEVICE, DINO_MODEL_DIR, SAM_MODEL_DIR, ACTION_MODEL_PATH, STATS_PATH, airsim_client
from uav_search.map_updating_numpy import map_update
from uav_search.policy_runtime import MockVecEnv

GRID_SCALE = 5.0
ATTRACTION_MAP_SIZE = (40, 40, 10)
OBSTACLE_MAP_SIZE = (40, 40, 10)
UAV_START_GRID_POS = np.array([20, 20, 5])

OBSERVATION_SPACE = spaces.Dict({
            "attraction_map_input": spaces.Box(low=0, high=1, shape=(10, 20, 20), dtype=np.float32),
            "exploration_map_input": spaces.Box(low=0, high=1000, shape=(10, 20, 20), dtype=np.float32),
            "obstacle_map_input": spaces.Box(low=0, high=1, shape=(4, 8, 8), dtype=np.float32)
        })
ACTION_SPACE = spaces.Discrete(6)

YAW_ANGLES = [0, -90, 180, 90]  # North, West, South, East

class UAVSearchAgent:
    def __getstate__(self):
        state = self.__dict__.copy()
        state['manager'] = None  # Manager proxies/events remain picklable under spawn.
        return state

    def __init__(self, start_position: airsim.Vector3r, target_position: airsim.Vector3r, object_name: str, object_description: str, log_dir="experiment_logs", max_steps=200, map_mode="source", startup_timeout=300, record_demo=False, mission_profile=None):
        self.mission_profile = mission_profile
        self.record_demo = record_demo
        self.max_steps = max_steps
        self.map_mode = map_mode
        self.startup_timeout = startup_timeout
        self.start_position = start_position
        self.start_orientation = airsim.utils.to_quaternion(0, 0, 0)
        self.target_position = target_position
        self.object_name = object_name
        self.object_description = object_description

        self.log_dir = log_dir
        os.makedirs(self.log_dir, exist_ok=True)
        timestamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        self.log_file = os.path.join(self.log_dir, f"experiment_{timestamp}.json")

        self.manager = multiprocessing.Manager()
        self._initialize_shared_memory()
        self.pose_ready = multiprocessing.Event()
        self.map_ready = multiprocessing.Event()
        self.detector_ready = multiprocessing.Event()
        self.event_lock = self.manager.Lock()

    def _event(self, kind, **details):
        if self.mission_profile is None:
            return
        with self.event_lock:
            with open(os.path.join(self.log_dir, 'mission_events.jsonl'), 'a') as handle:
                handle.write(json.dumps({'time': time.monotonic(), 'kind': kind, **details}) + '\n')

    def _initialize_shared_memory(self):
        attraction_map = np.zeros((*ATTRACTION_MAP_SIZE, 2), dtype=np.float32)
        attraction_map[..., 1] = -1  # Initialize weights to -1
        exploration_map = np.zeros(ATTRACTION_MAP_SIZE, dtype=np.float32)
        obstacle_map = np.zeros(OBSTACLE_MAP_SIZE, dtype=np.float32)

        self.shared_maps = self.manager.dict({
            'attraction_map_buffer': attraction_map.tobytes(),
            'exploration_map_buffer': exploration_map.tobytes(),
            'obstacle_map_buffer': obstacle_map.tobytes(),
        })

        self.shared_detection_info = self.manager.dict({
            'detection_success': False,
            'detected_position': self.manager.list([0.0, 0.0, 0.0]),
            'reach_max_steps': False,
            'terminated': False, 'planning_cycles': 0, 'detection_cycles': 0,
            'completed_actions': 0, 'phase': 'loading perception models',
            'obstacle_updates': 0, 'map_version': 0, 'last_map_at': None,
            'planning_busy': False, 'semantic_delay_active': False,
            'safety_interventions': 0, 'candidate_inspections': 0, 'candidate_confirmations': 0
        })

        self.data_lock = self.manager.Lock()
        self.detection_lock = self.manager.Lock()

    def _update_uav_pose_from_airsim(self, state: airsim.MultirotorState):
        position = state.kinematics_estimated.position
        orientation = state.kinematics_estimated.orientation

        delta_position = np.array([
            position.x_val - self.start_position.x_val,
            position.y_val - self.start_position.y_val,
            position.z_val - self.start_position.z_val
        ])
        
        grid_position = np.round(delta_position / GRID_SCALE).astype(int) + UAV_START_GRID_POS

        _, _, yaw_rad = airsim.to_eularian_angles(orientation)
        yaw_deg = np.degrees(yaw_rad)
        
        if -45 <= yaw_deg <= 45:
            grid_orientation = 0  # north
        elif -135 < yaw_deg <= -45:
            grid_orientation = 1  # west
        elif yaw_deg > 135 or yaw_deg < -135:
            grid_orientation = 2  # south
        else:
            grid_orientation = 3  # east
            
        uav_pose = {'position': grid_position, 'orientation': grid_orientation}
        return uav_pose

    def _action_process(self):
        
        action_client = airsim_client()
        action_client.confirmConnection()
        action_client.reset()
        action_client.enableApiControl(True)
        action_client.armDisarm(True)

        action_client.takeoffAsync().join()
        pose = airsim.Pose(self.start_position, self.start_orientation)
        action_client.simSetVehiclePose(pose, True)
        action_client.hoverAsync().join()
        if self.mission_profile and 'camera_pitch_degrees' in self.mission_profile:
            camera_pose = airsim.Pose(airsim.Vector3r(.5, 0, 0), airsim.to_quaternion(
                np.radians(self.mission_profile['camera_pitch_degrees']), 0, 0))
            action_client.simSetCameraPose('0', camera_pose)
        if self.mission_profile and self.mission_profile.get('separate_collision_camera'):
            action_client.simSetCameraPose('1', airsim.Pose(airsim.Vector3r(.5, 0, 0), airsim.to_quaternion(0, 0, 0)))
        desired_fov = (self.mission_profile or {}).get('camera_fov_degrees', 90)
        action_client.simSetCameraFov('0', desired_fov)
        collision_camera = '1' if (self.mission_profile or {}).get('separate_collision_camera') else '0'
        action_client.simSetCameraFov(collision_camera, desired_fov)
        action_fov = action_client.simGetCameraInfo(collision_camera).fov
        self.shared_detection_info['camera_fov_degrees'] = desired_fov
        self.shared_detection_info['collision_camera'] = collision_camera
        
        self.pose_ready.set()
        uav_pose = {'position': UAV_START_GRID_POS, 'orientation': 0}
        path_length = 0.0
        
        action_model = PPO.load(ACTION_MODEL_PATH, device=DEVICE)
        mock_env = MockVecEnv(OBSERVATION_SPACE, ACTION_SPACE)
        vec_normalize_object = VecNormalize.load(STATS_PATH, mock_env)
        vec_normalize_object.training = False
        vec_normalize_object.norm_reward = False
        if self.mission_profile and self.mission_profile.get('initial_climb_m'):
            observation_z = self.start_position.z_val - self.mission_profile['initial_climb_m']
            self._event('initial_observation_climb', start=self.start_position.to_numpy_array().tolist(), target_z=observation_z)
            action_client.moveToZAsync(observation_z, 2, timeout_sec=12).join()
        
        is_success = False
        oracle_success_achieved = False
        termination_reason = "max_steps_reached"
        navigation_error = float('inf')

        start_pos_vec = np.array([self.start_position.x_val, self.start_position.y_val, self.start_position.z_val])
        target_pos_vec = np.array([self.target_position.x_val, self.target_position.y_val, self.target_position.z_val])
        optimal_path_length = np.linalg.norm(start_pos_vec - target_pos_vec)
        
        experiment_log = {
            "setup": {
                "start_position": [start_pos_vec[0],start_pos_vec[1],start_pos_vec[2]],
                "target_position": [target_pos_vec[0],target_pos_vec[1],target_pos_vec[2]],
                "object_name": self.object_name
            },
            "step_data": [],
            "episode_summary": {}
        }
        
        print("[Action] Waiting for first semantic map and detector...", flush=True)
        if not self.map_ready.wait(self.startup_timeout) or not self.detector_ready.wait(self.startup_timeout):
            raise TimeoutError("Perception startup did not complete")
        print("[Action] Initialize complete.", flush=True)
        self.shared_detection_info['phase'] = 'exploring'
        scan_anchor = self.start_position.to_numpy_array()
        last_scan_at = time.monotonic()
        guidance_escape = 0
        guidance_blocked = 0
        observation_distance = (self.mission_profile or {}).get('semantic_observation_distance_m', 20)
        coverage = []
        coverage_index = 0
        if (self.mission_profile or {}).get('coverage_search'):
            from uav_search.search_coverage import coverage_goals
            coverage = coverage_goals(self.start_position.to_numpy_array(), ATTRACTION_MAP_SIZE,
                self.mission_profile['map_boundary_margin_cells'],
                self.mission_profile.get('coverage_sectors',8),
                self.mission_profile.get('coverage_ring_fractions',[.65,.32]))
            observation_distance = self.mission_profile.get('coverage_reach_distance_m',3)
            self._event('coverage_plan_created', generated_from='official start and map extent only', regions=coverage)

        for i in range(self.max_steps):
            log_entry = {'step': i}
            force_scan = False
            if coverage and coverage_index<len(coverage):
                current = action_client.getMultirotorState().kinematics_estimated.position.to_numpy_array()
                if np.linalg.norm((np.asarray(coverage[coverage_index]['point'])-current)[:2])<=observation_distance:
                    self._event('coverage_region_reached', region=coverage_index, position=current.tolist(), **coverage[coverage_index])
                    coverage_index += 1
                    force_scan = True
            landmark = getattr(self, '_semantic_scan_landmark', None)
            if landmark is not None and self.mission_profile.get('semantic_waypoint_control'):
                current = action_client.getMultirotorState().kinematics_estimated.position.to_numpy_array()
                if np.linalg.norm((np.asarray(landmark)-current)[:2]) <= observation_distance:
                    self._viewed_semantic_landmarks = getattr(self, '_viewed_semantic_landmarks', []) + [landmark]
                    self._semantic_scan_landmark = None
                    force_scan = True
            if self.mission_profile and self.mission_profile.get('active_scan_distance_m'):
                current = action_client.getMultirotorState().kinematics_estimated.position.to_numpy_array()
                should_scan = (force_scan or (i == 0 and self.mission_profile.get('initial_scan')) or np.linalg.norm(current - scan_anchor) >= self.mission_profile['active_scan_distance_m']
                               or time.monotonic()-last_scan_at > self.mission_profile.get('active_scan_idle_s', 45))
                if should_scan and not self.shared_detection_info['detection_success'] and not self.shared_detection_info.get('pending_candidate'):
                    self._scan_surroundings(action_client)
                    scan_anchor = action_client.getMultirotorState().kinematics_estimated.position.to_numpy_array()
                    last_scan_at = time.monotonic()

            with self.detection_lock:
                is_detected = self.shared_detection_info['detection_success']
            if is_detected:
                self.shared_detection_info['phase'] = 'approaching detected candidate'
                detected_pos_list = list(self.shared_detection_info['detected_position'])
                detected_pos_vec = np.array(detected_pos_list)
                print(f"[Action] Detection success! Moving to detected position: {detected_pos_list}")
                # Ground truth is used only for metrics, never for commanded navigation.
                position = action_client.getMultirotorState().kinematics_estimated.position
                cruise_z = min(position.z_val, detected_pos_list[2] - 10,
                               self.mission_profile.get('approach_cruise_z',position.z_val))
                approach_xy=detected_pos_vec[:2].copy()
                standoff=self.mission_profile.get('approach_standoff_m',0)
                if standoff:
                    offset=position.to_numpy_array()[:2]-approach_xy
                    direction=offset/np.linalg.norm(offset) if np.linalg.norm(offset)>1e-3 else np.array([1.,0.])
                    approach_xy+=direction*standoff
                goals = [(position.x_val, position.y_val, cruise_z),
                         (*approach_xy, cruise_z),
                         (*approach_xy, detected_pos_list[2] - 5)]
                self._event('target_approach_started', visual_estimate=detected_pos_list, goals=goals)
                approach_aborted=False
                for segment, goal in enumerate(goals):
                    if segment==2 and self.mission_profile.get('approach_depth_guard'):
                        from uav_search.visual_tracking import descent_column_clearance
                        current=action_client.getMultirotorState().kinematics_estimated.position.to_numpy_array()
                        angle=float(np.arctan2(current[1]-detected_pos_vec[1],current[0]-detected_pos_vec[0]))
                        parking=[current[:2].tolist()]
                        for radius in [self.mission_profile.get('approach_standoff_m',4),6]:
                            parking += [(detected_pos_vec[:2]+radius*np.array([np.cos(angle+np.radians(a)),np.sin(angle+np.radians(a))])).tolist()
                                        for a in [0,45,-45,90,-90,135,-135,180]]
                        clear=False
                        for trial,xy in enumerate(parking):
                            if trial:
                                before_parking=action_client.getMultirotorState().kinematics_estimated.position.to_numpy_array()
                                action_client.moveToPositionAsync(float(xy[0]),float(xy[1]),float(cruise_z),2,timeout_sec=20).join()
                                after_parking=action_client.getMultirotorState().kinematics_estimated.position.to_numpy_array()
                                path_length+=float(np.linalg.norm(after_parking-before_parking))
                            action_client.hoverAsync().join()
                            action_client.simSetCameraPose('0',airsim.Pose(airsim.Vector3r(.5,0,0),airsim.to_quaternion(np.radians(-90),0,0)))
                            _,down_depth,_,_,_,_=get_images(action_client)
                            actual=action_client.getMultirotorState().kinematics_estimated.position.to_numpy_array()
                            required=float(goal[2]-actual[2])
                            clearance,clear=descent_column_clearance(down_depth,required)
                            estimated_endpoint_distance=float(np.linalg.norm(np.r_[actual[:2],goal[2]]-detected_pos_vec))
                            clear=clear and estimated_endpoint_distance<=8
                            self._event('approach_parking_checked',trial=trial,position=actual.tolist(),
                                clearance_m=clearance,required_descent_m=required,margin_m=1.5,
                                estimated_endpoint_distance_m=estimated_endpoint_distance,clear=bool(clear))
                            if clear:
                                goal=(float(actual[0]),float(actual[1]),float(goal[2]))
                                break
                        if not clear:
                            approach_aborted=True
                            termination_reason='no_safe_descent_column'
                            break
                    before = action_client.getMultirotorState().kinematics_estimated.position.to_numpy_array()
                    action_client.moveToPositionAsync(*goal, 3, timeout_sec=30).join()
                    after = action_client.getMultirotorState().kinematics_estimated.position.to_numpy_array()
                    path_length += float(np.linalg.norm(after - before))
                    self._event('target_approach_segment', segment=segment, before=before.tolist(), goal=goal, after=after.tolist())
                after=action_client.getMultirotorState().kinematics_estimated.position.to_numpy_array()
                navigation_error = float(np.linalg.norm(after - target_pos_vec))
                is_success = not approach_aborted and navigation_error < 10 and not action_client.simGetCollisionInfo().has_collided
                oracle_success_achieved = oracle_success_achieved or navigation_error < 10
                if not approach_aborted:
                    termination_reason = "detection_success" if is_success else "detection_failure_inaccurate"
                self._event('target_approach_finished', final_position=after.tolist(), visual_estimate=detected_pos_list,
                            evaluation_distance_m=float(navigation_error), success=bool(is_success))
                if not approach_aborted:
                    state=action_client.getMultirotorState()
                    delta=detected_pos_vec-state.kinematics_estimated.position.to_numpy_array()
                    _,_,body_yaw=airsim.to_eularian_angles(state.kinematics_estimated.orientation)
                    camera_yaw=np.arctan2(delta[1],delta[0])-body_yaw
                    camera_pitch=-np.arctan2(delta[2],max(np.linalg.norm(delta[:2]),.1))
                    action_client.simSetCameraPose('0',airsim.Pose(airsim.Vector3r(.5,0,0),airsim.to_quaternion(camera_pitch,0,camera_yaw)))
                    image,_,_,_,_,_=get_images(action_client)
                    image.save(os.path.join(self.log_dir,'final_target_view.png'))
                print('[Action] Approach finished:',termination_reason)
                break

            pending = self.shared_detection_info.get('pending_candidate')
            parallax_observation = False
            if pending is not None and time.monotonic() > self.shared_detection_info.get('pending_candidate_expires_at',
                    self.shared_detection_info.get('pending_candidate_at', 0)+45):
                pending = None
                self.shared_detection_info.pop('pending_candidate', None)
            if pending is not None:
                geometry_reference=self.shared_detection_info.get('pending_geometry_reference')
                geometry_used=getattr(self,'_geometry_observed_candidates',[])
                if (self.mission_profile.get('inspect_structural_reference_view') and geometry_reference
                    and not self.shared_detection_info.get('pending_appearance_match')
                    and np.linalg.norm(np.asarray(pending)-geometry_reference['candidate'])<5
                    and not any(np.linalg.norm(np.asarray(pending)-old)<8 for old in geometry_used)):
                    self._geometry_observed_candidates=geometry_used+[pending]
                    self._reobserve_reference(action_client,pending,geometry_reference['position'],
                        geometry_reference['orientation'],purpose='unconfirmed_structural_observation')
                    last_scan_at=time.monotonic()
                    scan_anchor=action_client.getMultirotorState().kinematics_estimated.position.to_numpy_array()
                    continue
                reference=self.shared_detection_info.get('pending_reference_position')
                reference_point=self.shared_detection_info.get('pending_reference_candidate')
                used=getattr(self,'_reference_observed_candidates',[])
                if (self.mission_profile.get('confirmation_reference_view') and reference is not None
                    and reference_point is not None and np.linalg.norm(np.asarray(pending)-reference_point)<5
                    and not any(np.linalg.norm(np.asarray(pending)-old)<8 for old in used)):
                    self._reference_observed_candidates=used+[pending]
                    self._reobserve_reference(action_client,pending,reference,
                        self.shared_detection_info.get('pending_reference_orientation'))
                    last_scan_at=time.monotonic()
                    scan_anchor=action_client.getMultirotorState().kinematics_estimated.position.to_numpy_array()
                    continue
                state = action_client.getMultirotorState()
                position = state.kinematics_estimated.position.to_numpy_array()
                delta = np.asarray(pending) - position
                bearing = float(np.degrees(np.arctan2(delta[1], delta[0])))
                relative_camera_yaw=0
                standoff=self.mission_profile.get('candidate_observation_standoff_m')
                if standoff:
                    from uav_search.visual_tracking import observation_heading
                    bearing,relative_camera_yaw,mode=observation_heading(position,pending,standoff)
                    parallax_observation=True
                    self._event('candidate_oblique_observation',candidate=pending,mode=mode,heading=bearing,
                                horizontal_distance_m=float(np.linalg.norm(delta[:2])),standoff_m=standoff)
                elif self.mission_profile.get('candidate_parallax_observation') and np.linalg.norm(delta[:2])<8:
                    parallax_observation = True
                    bearing += 90
                    relative_camera_yaw=-90
                    self._event('candidate_parallax_observation', candidate=pending, heading=bearing)
                action_client.rotateToYawAsync(bearing, timeout_sec=3).join()
                pitch = float(np.clip(-np.arctan2(delta[2], max(np.linalg.norm(delta[:2]), 1)), np.radians(-70), np.radians(-10)))
                action_client.simSetCameraPose('0', airsim.Pose(airsim.Vector3r(.5, 0, 0),
                    airsim.to_quaternion(pitch, 0, np.radians(relative_camera_yaw))))
                self.shared_detection_info['phase'] = ('inspecting appearance-matched candidate'
                    if self.shared_detection_info.get('pending_appearance_match') else 'inspecting unconfirmed visual hypothesis')
            else:
                self.shared_detection_info['phase'] = 'exploring'

            guiding = None
            if pending is None and coverage and coverage_index<len(coverage):
                if guidance_escape:
                    guidance_escape -= 1
                else:
                    guiding = np.asarray(coverage[coverage_index]['point'])
                    position = action_client.getMultirotorState().kinematics_estimated.position.to_numpy_array()
                    delta = guiding-position
                    bearing = float(np.degrees(np.arctan2(delta[1],delta[0])))
                    action_client.rotateToYawAsync(bearing,timeout_sec=3).join()
                    action_client.simSetCameraPose('0',airsim.Pose(airsim.Vector3r(.5,0,0),
                        airsim.to_quaternion(np.radians(self.mission_profile.get('camera_pitch_degrees',-30)),0,0)))
                    self.shared_detection_info['phase']='covering search region '+str(coverage_index)
            if pending is None and self.mission_profile and self.mission_profile.get('semantic_waypoint_control'):
                if guidance_escape:
                    guidance_escape -= 1
                elif getattr(self, '_semantic_scan_landmark', None) is not None:
                    guiding = np.asarray(self._semantic_scan_landmark)
                    position = action_client.getMultirotorState().kinematics_estimated.position.to_numpy_array()
                    delta = guiding-position
                    bearing = float(np.degrees(np.arctan2(delta[1], delta[0])))
                    action_client.rotateToYawAsync(bearing, timeout_sec=3).join()
                    action_client.simSetCameraPose('0', airsim.Pose(airsim.Vector3r(.5,0,0), airsim.to_quaternion(np.radians(-45),0,0)))
                    self.shared_detection_info['phase'] = 'following observed semantic memory'

            if self.mission_profile and self.mission_profile.get('separate_collision_camera'):
                from uav_search.airsim_utils import get_forward_depth
                depth_image, camera_position, camera_orientation = get_forward_depth(action_client)
            else:
                _, depth_image, camera_position, camera_orientation, _, _ = get_images(action_client)
            camera_fov = action_fov
            uav_pose = self._update_uav_pose_from_airsim(action_client.getMultirotorState())
            step_start_time = time.time()
            with self.data_lock:
                obstacle_map_copy = np.frombuffer(self.shared_maps['obstacle_map_buffer'], dtype=np.float32).reshape(OBSTACLE_MAP_SIZE)
            
            new_obstacle_map = obstacle_update(obstacle_map_copy, self.start_position, depth_image, camera_fov, camera_position, camera_orientation)
            
            with self.data_lock:
                self.shared_maps['obstacle_map_buffer'] = new_obstacle_map.tobytes()
                self.shared_detection_info['obstacle_updates'] += 1
                attraction_map_copy = np.frombuffer(self.shared_maps['attraction_map_buffer'], dtype=np.float32).reshape((*ATTRACTION_MAP_SIZE, 2))
                exploration_map_copy = np.frombuffer(self.shared_maps['exploration_map_buffer'], dtype=np.float32).reshape(ATTRACTION_MAP_SIZE)
                input_map_version = self.shared_detection_info['map_version']
                input_map_timestamp = self.shared_detection_info['last_map_at']
            
            action_model_input = map_input_preparation(attraction_map_copy, exploration_map_copy, new_obstacle_map, uav_pose)
            normalized_obs = vec_normalize_object.normalize_obs(action_model_input)
            action, _ = action_model.predict(normalized_obs, deterministic=True)
            action = int(action)
            if self.mission_profile is not None and not self.mission_profile.get('paper_protocol', False):
                import torch
                from uav_search.mission import safe_ppo_action
                state = action_client.getMultirotorState()
                _, _, current_yaw = airsim.to_eularian_angles(state.kinematics_estimated.orientation)
                tensor, _ = action_model.policy.obs_to_tensor(normalized_obs)
                with torch.no_grad():
                    probabilities = action_model.policy.get_distribution(tensor).distribution.probs.cpu().numpy()[0]
                action, proposed, reason, feasible = safe_ppo_action(
                    probabilities, state.kinematics_estimated.position.to_numpy_array(), current_yaw,
                    depth_image, self.start_position.to_numpy_array(), new_obstacle_map, self.mission_profile,
                    camera_position=camera_position, camera_orientation=camera_orientation, depth_fov=camera_fov)
                log_entry.update(ppo_proposed=proposed, feasible_actions=feasible, selection_reason=reason)
                self.shared_detection_info['last_selection_reason'] = reason
                if action != proposed:
                    self.shared_detection_info['safety_interventions'] += 1
                    self._event('safety_filter', proposed=proposed, selected=action, reason=reason)
                if pending is not None:
                    candidate_distance = np.linalg.norm((np.asarray(pending)-state.kinematics_estimated.position.to_numpy_array())[:2])
                    inspection_action = 0 if candidate_distance > 6 or parallax_observation else (5 if self.shared_detection_info.get('pending_appearance_match') else 1)
                    if feasible[inspection_action]:
                        action = inspection_action
                        log_entry['action_source'] = 'candidate_inspection'
                        self.shared_detection_info['last_selection_reason'] = 'visual candidate inspection'
                    elif self.mission_profile.get('candidate_obstacle_ascend') and not feasible[0] and feasible[4]:
                        action = 4
                        log_entry['action_source'] = 'candidate_clearance'
                        self._event('candidate_clearance', action=4, reason='ascend over depth-observed obstruction')
                elif guiding is not None:
                    if feasible[0]:
                        action = 0
                        guidance_blocked = 0
                        log_entry['action_source'] = 'coverage_search' if coverage else 'semantic_memory_guidance'
                        self.shared_detection_info['last_selection_reason'] = 'generated coverage region' if coverage else 'observed semantic waypoint'
                    else:
                        guidance_escape = 2
                        guidance_blocked += 1
                        self._event('semantic_guidance_escape', point=guiding.tolist(), selected=action)
                        if guidance_blocked >= 3:
                            if coverage:
                                self._event('coverage_region_skipped', region=coverage_index, reason='repeated fresh-depth obstruction')
                                coverage_index += 1
                            self._viewed_semantic_landmarks = getattr(self, '_viewed_semantic_landmarks', []) + [guiding.tolist()]
                            self._semantic_scan_landmark = None
                            guidance_blocked = 0
            log_entry.setdefault('action_source', 'ppo')
            self.shared_detection_info['action_id'] = action
            self.shared_detection_info['action_step'] = i

            log_entry['step_duration'] = time.time() - step_start_time
            log_entry['uav_pose_before_action'] = {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in uav_pose.items()}
            log_entry['action_taken'] = action
            last_map = input_map_timestamp
            log_entry['map_version'] = input_map_version
            log_entry['semantic_map_age_s'] = time.monotonic() - last_map if last_map is not None else None
            log_entry['obstacle_version'] = self.shared_detection_info['obstacle_updates']
            log_entry['during_semantic_delay'] = self.shared_detection_info['semantic_delay_active']
            self._event('action_selected', action=action, step=i, action_source=log_entry['action_source'], map_version=log_entry['map_version'],
                        map_age_s=log_entry['semantic_map_age_s'], obstacle_version=log_entry['obstacle_version'],
                        during_semantic_delay=log_entry['during_semantic_delay'])
            from uav_search.trace import emit
            emit('policy_decision', step=i, map_version=input_map_version,
                 semantic_map_age_s=log_entry['semantic_map_age_s'], pose=uav_pose,
                 shared_attraction=attraction_map_copy, shared_exploration=exploration_map_copy,
                 shared_obstacle=new_obstacle_map, crop=action_model_input, normalized=normalized_obs,
                 proposed_action=log_entry.get('ppo_proposed', action), selected_action=action,
                 probabilities=probabilities if self.mission_profile and not self.mission_profile.get('paper_protocol') else None,
                 feasible=log_entry.get('feasible_actions'), source=log_entry['action_source'])

            state = action_client.getMultirotorState()
            position = state.kinematics_estimated.position
            orientation = state.kinematics_estimated.orientation
            _, _, yaw = airsim.to_eularian_angles(orientation)
            
            movement_distance = (self.mission_profile or {}).get('candidate_step_m',4.) if pending is not None else 10.0
            if guiding is not None:
                remaining = np.linalg.norm((guiding-position.to_numpy_array())[:2])
                from uav_search.search_coverage import guided_step_distance
                movement_distance = guided_step_distance(remaining, observation_distance)
            dx = movement_distance * np.cos(yaw)
            dy = movement_distance * np.sin(yaw)
            new_position = airsim.Vector3r(position.x_val + dx, position.y_val + dy, position.z_val)
            
            if action == 0:
                action_client.moveToPositionAsync(new_position.x_val, new_position.y_val, new_position.z_val, 3, timeout_sec=5).join()
            elif action == 1:
                target_yaw = YAW_ANGLES[(uav_pose['orientation'] + 1) % 4]
                action_client.rotateToYawAsync(target_yaw, timeout_sec=3).join()
            elif action == 2:
                target_yaw = YAW_ANGLES[(uav_pose['orientation'] - 1 + 4) % 4]
                action_client.rotateToYawAsync(target_yaw, timeout_sec=3).join()
            elif action == 3:
                target_yaw = YAW_ANGLES[(uav_pose['orientation'] + 2) % 4]
                action_client.rotateToYawAsync(target_yaw, timeout_sec=3).join()
            elif action == 4:
                action_client.moveToZAsync(position.z_val - 5.0, 2, timeout_sec=3).join()
            elif action == 5:
                action_client.moveToZAsync(position.z_val + 5.0, 2, timeout_sec=3).join()

            print(f"[Action] Step {i} movement finished.")
            
            new_state = action_client.getMultirotorState()
            previous_position = position.to_numpy_array()
            current_position = new_state.kinematics_estimated.position.to_numpy_array()
            path_length += float(np.linalg.norm(current_position - previous_position))
            uav_pose = self._update_uav_pose_from_airsim(new_state)
            
            # Termination check
            should_terminate = False
            collision_info = action_client.simGetCollisionInfo()
            if collision_info.has_collided:
                should_terminate = True
                termination_reason = "collision"
            
            pos = uav_pose['position']
            if not (0 <= pos[0] < ATTRACTION_MAP_SIZE[0] and 0 <= pos[1] < ATTRACTION_MAP_SIZE[1] and 0 <= pos[2] < ATTRACTION_MAP_SIZE[2]):
                should_terminate = True
                termination_reason = "out_of_bounds"
                
            current_pos_vec = np.array([new_state.kinematics_estimated.position.x_val, new_state.kinematics_estimated.position.y_val, new_state.kinematics_estimated.position.z_val])
            dis_to_target_oracle = np.linalg.norm(current_pos_vec - target_pos_vec)
            if dis_to_target_oracle < 10:
                oracle_success_achieved = True

            log_entry['uav_pose_after_action'] = {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in uav_pose.items()}
            log_entry['distance_to_target_oracle'] = dis_to_target_oracle
            experiment_log["step_data"].append(log_entry)
            self.shared_detection_info['completed_actions'] = len(experiment_log['step_data'])
            self._event('action_completed', action=action, step=i, map_version=log_entry['map_version'])
            
            if should_terminate:
                print(f"[Action] Terminated due to: {termination_reason}")
                break

        print(f"[Action] Episode finished. Reason: {termination_reason}")
        self._event('mission_finished', reason=termination_reason, actions=len(experiment_log['step_data']))

        if not is_success and navigation_error == float('inf'):
            final_state = action_client.getMultirotorState()
            final_pos_vec = np.array([final_state.kinematics_estimated.position.x_val, final_state.kinematics_estimated.position.y_val, final_state.kinematics_estimated.position.z_val])
            navigation_error = np.linalg.norm(final_pos_vec - target_pos_vec)

        spl = 0.0
        if is_success:
            spl = optimal_path_length / max(optimal_path_length, path_length) if path_length > 0 else 1.0

        experiment_log["episode_summary"] = {
            "success": is_success,
            "oracle_success": oracle_success_achieved,
            "termination_reason": termination_reason,
            "total_steps": len(experiment_log["step_data"]),
            "path_length_actual": path_length,
            "path_length_optimal": optimal_path_length,
            "navigation_error": navigation_error,
            "spl": spl
        }

        with self.detection_lock:
            self.shared_detection_info['phase'] = 'finished'
            self.shared_detection_info['terminated'] = True
            if termination_reason == "max_steps_reached":
                self.shared_detection_info['reach_max_steps'] = True

        with open(self.log_file, 'w') as f:
            json.dump(experiment_log, f, indent=4)
        print(f"Log saved to {self.log_file}")

    def _reobserve_reference(self,client,point,reference,orientation=None,purpose='appearance_confirmation'):
        """Acquire new real views from current-run visual observation memory."""
        from uav_search.airsim_utils import get_images
        from uav_search.visual_tracking import reference_observation_goals,relative_camera_orientation
        self.shared_detection_info['confirming_reference_view']=True
        self.shared_detection_info['phase']='acquiring a second view from visual reference memory'
        self._event('reference_observation_started',candidate=point,reference=reference,orientation=orientation,purpose=purpose)
        world_orientation=airsim.Quaternionr.from_msgpack(orientation) if orientation else None
        reference_yaw=airsim.to_eularian_angles(world_orientation)[2] if world_orientation else 0.
        camera_offset=np.array([.5*np.cos(reference_yaw),.5*np.sin(reference_yaw),0.])
        reference_body=(np.asarray(reference)-camera_offset).tolist() if orientation else reference
        def look_at(target):
            state=client.getMultirotorState()
            current=state.kinematics_estimated.position.to_numpy_array()
            delta=np.asarray(target)-current
            heading=float(np.degrees(np.arctan2(delta[1],delta[0])))
            client.rotateToYawAsync(heading,timeout_sec=3).join()
            pitch=-np.arctan2(delta[2],max(np.linalg.norm(delta[:2]),.1))
            client.simSetCameraPose('0',airsim.Pose(airsim.Vector3r(.5,0,0),airsim.to_quaternion(pitch,0,0)))
        def move(goal):
            before=client.getMultirotorState().kinematics_estimated.position.to_numpy_array()
            distance=float(np.linalg.norm(np.asarray(goal)-before))
            low,high=self.mission_profile.get('inspection_z_limits',self.mission_profile['flight_z_limits'])
            if not low<=goal[2]<=high:
                self._event('reference_motion_rejected',goal=goal,reason='inspection altitude limits')
                return False
            if distance<1:
                return True
            look_at(goal)
            _,depth,_,_,_,_=get_images(client)
            h,w=depth.shape
            patch=depth[max(0,h//2-8):h//2+9,max(0,w//2-8):w//2+9]
            valid=patch[np.isfinite(patch)&(patch>0)]
            clearance=float(np.min(valid)) if valid.size else 0.
            allowed=valid.size>=patch.size*.8 and clearance>distance+1.5
            self._event('reference_motion_checked',goal=goal,from_position=before.tolist(),
                        clearance_m=clearance,required_m=distance+1.5,allowed=bool(allowed))
            if not allowed:
                return False
            client.moveToPositionAsync(*[float(v) for v in goal],2,timeout_sec=30).join()
            after=client.getMultirotorState().kinematics_estimated.position.to_numpy_array()
            self._event('reference_observation_motion',before=before.tolist(),goal=goal,after=after.tolist())
            return True
        def restore_view():
            client.hoverAsync().join()
            if world_orientation is None:
                look_at(point)
                return
            client.rotateToYawAsync(float(np.degrees(reference_yaw)),timeout_sec=3).join()
            client.hoverAsync().join()
            body=client.getMultirotorState().kinematics_estimated.orientation
            client.simSetCameraPose('0',airsim.Pose(airsim.Vector3r(.5,0,0),relative_camera_orientation(body,world_orientation)))
        try:
            if not move(reference_body):
                return
            for goal in reference_observation_goals(point,reference,
                    offsets=self.mission_profile.get('reference_observation_offsets_m') if purpose!='appearance_confirmation' else None,
                    include_lateral=purpose=='appearance_confirmation'):
                if self.shared_detection_info['detection_success']:
                    break
                body_goal=(np.asarray(goal)-camera_offset).tolist() if orientation else goal
                if not move(body_goal):
                    continue
                restore_view()
                self._event('reference_observation_view',candidate=point,
                            position=client.getMultirotorState().kinematics_estimated.position.to_numpy_array().tolist())
                deadline=time.monotonic()+self.mission_profile.get('reference_view_hold_s',18)
                while time.monotonic()<deadline and not self.shared_detection_info['detection_success']:
                    time.sleep(.2)
                if not move(reference_body):
                    break
        finally:
            look_at(point)
            self.shared_detection_info['confirming_reference_view']=False
            self._event('reference_observation_finished',confirmed=bool(self.shared_detection_info['detection_success']))

    def _scan_surroundings(self, client):
        """Observe the ground at current PPO-generated locations; no reference target position."""
        def candidate_ready():
            return self.shared_detection_info.get('pending_candidate') and (
                not self.mission_profile.get('scan_finish_unconfirmed') or
                self.shared_detection_info.get('pending_appearance_match'))
        client.hoverAsync().join()
        state = client.getMultirotorState()
        _, _, yaw = airsim.to_eularian_angles(state.kinematics_estimated.orientation)
        initial_yaw = float(np.degrees(yaw))
        scan_pitch = (self.mission_profile.get('initial_scan_pitch_degrees', self.mission_profile['scan_pitch_degrees'])
                      if self.shared_detection_info.get('panorama_views', 0) == 0 else self.mission_profile['scan_pitch_degrees'])
        self.shared_detection_info['phase'] = 'panoramic ground observation'
        self._event('panorama_started', position=state.kinematics_estimated.position.to_numpy_array().tolist())
        views = [(offset, pitch) for pitch in self.mission_profile.get('scan_pitches_degrees', [scan_pitch])
                 for offset in self.mission_profile.get('scan_headings', [0, 90, 180, -90])]
        for offset, view_pitch in views:
            if self.shared_detection_info['detection_success'] or candidate_ready():
                break
            heading = (initial_yaw+offset+180) % 360 - 180
            self.shared_detection_info['active_panorama_view_id'] = 0
            client.simSetCameraPose('0', airsim.Pose(airsim.Vector3r(.5, 0, 0),
                airsim.to_quaternion(np.radians(view_pitch), 0, 0)))
            client.rotateToYawAsync(heading, timeout_sec=3).join()
            self.shared_detection_info['panorama_views'] = self.shared_detection_info.get('panorama_views', 0) + 1
            view_id = self.shared_detection_info['panorama_views']
            self.shared_detection_info['active_panorama_view_id'] = view_id
            self._event('panorama_view', heading=heading, pitch=view_pitch, view_id=view_id)
            started = time.monotonic()
            deadline = started + self.mission_profile.get('scan_detection_timeout_s', 45)
            while time.monotonic() < deadline:
                if self.shared_detection_info['detection_success'] or candidate_ready():
                    break
                if (time.monotonic() - started >= self.mission_profile['scan_dwell_seconds']
                    and self.shared_detection_info.get('processed_panorama_view_id', 0) >= view_id):
                    break
                time.sleep(.15)
            self._event('panorama_view_processed', view_id=view_id,
                        processed=self.shared_detection_info.get('processed_panorama_view_id', 0) >= view_id,
                        elapsed_s=time.monotonic()-started)
        self.shared_detection_info['active_panorama_view_id'] = 0
        self._event('panorama_finished')
        if (self.mission_profile.get('scan_finish_unconfirmed') and self.shared_detection_info.get('pending_candidate')
            and not self.shared_detection_info.get('pending_appearance_match')):
            self.shared_detection_info['pending_candidate_expires_at']=time.monotonic()+self.mission_profile.get('unconfirmed_observation_timeout_s',45)
            self._event('hypothesis_observation_deferred_until_scan_finished',candidate=self.shared_detection_info['pending_candidate'])
        pitch = np.radians(self.mission_profile.get('camera_pitch_degrees', 0))
        client.simSetCameraPose('0', airsim.Pose(airsim.Vector3r(.5, 0, 0), airsim.to_quaternion(pitch, 0, 0)))
        if not self.shared_detection_info.get('pending_candidate'):
            heading = initial_yaw
            if self.mission_profile.get('semantic_memory_scan_heading'):
                from uav_search.mission import semantic_scan_goal
                current = client.getMultirotorState().kinematics_estimated.position.to_numpy_array()
                visited = getattr(self, '_viewed_semantic_landmarks', [])
                previous = getattr(self, '_semantic_scan_landmark', None)
                observation_distance = self.mission_profile.get('semantic_observation_distance_m', 20)
                if previous is not None and np.linalg.norm(np.asarray(previous)[:2]-current[:2]) <= observation_distance:
                    visited.append(previous)
                with self.data_lock:
                    attraction = np.frombuffer(self.shared_maps['attraction_map_buffer'], dtype=np.float32).reshape((*ATTRACTION_MAP_SIZE, 2)).copy()
                    version = self.shared_detection_info['map_version']
                landmark = semantic_scan_goal(attraction, self.start_position.to_numpy_array(), current, visited)
                selection = 'high_relevance'
                if (previous is not None and self.mission_profile.get('retain_semantic_waypoint')
                    and np.linalg.norm(np.asarray(previous)[:2]-current[:2]) > observation_distance):
                    landmark = {'point': previous, 'attraction': None,
                                'distance_m': float(np.linalg.norm(np.asarray(previous)[:2]-current[:2]))}
                    selection = 'continue_observed_waypoint'
                if landmark is None and self.mission_profile.get('semantic_context_fallback_score'):
                    landmark = semantic_scan_goal(attraction, self.start_position.to_numpy_array(), current, visited,
                        threshold=self.mission_profile['semantic_context_fallback_score'])
                    selection = 'observed_context_fallback'
                if landmark:
                    delta = np.asarray(landmark['point'])-current
                    heading = float(np.degrees(np.arctan2(delta[1], delta[0])))
                    self._semantic_scan_landmark = landmark['point']
                    self._event('semantic_memory_heading', heading=heading, map_version=version, selection=selection, **landmark)
                self._viewed_semantic_landmarks = visited
            client.rotateToYawAsync(heading, timeout_sec=3).join()

    def _complete_appearance_check(self, pil_image, candidate, verification, active, view, tracks, captured_at=None):
        from uav_search.mission import save_candidate, may_inspect_color_candidate
        if self.mission_profile.get('require_depth_walls'):
            evidence=getattr(active,'depth_wall_evidence',None)
            retained=bool(evidence and np.linalg.norm(np.asarray(evidence['point'])-candidate['point'])<=self.mission_profile.get('confirmation_position_tolerance_m',5))
            verification=dict(verification,model_match=verification['match'],depth_wall_verified=retained)
            if verification['match'] and not retained:
                verification.update(match=False,geometry_rejection='No retained depth evidence of enclosing side walls',
                    needs_closer_view=not candidate.get('depth_wall_support',{}).get('clearly_without_walls',False),
                    inspection_confidence=.8)
        view=dict(view,depth_wall_support=candidate.get('depth_wall_support'))
        inspection = self.shared_detection_info['candidate_inspections'] + 1
        self.shared_detection_info['candidate_inspections'] = inspection
        save_candidate(self.log_dir, inspection, pil_image, candidate, verification)
        confirmed = active.accept(candidate['point'], view, verification)
        support=candidate.get('depth_wall_support',{})
        observation_priority=2 if support.get('supported') else (1 if support.get('vertical_pixels',0)>0 else 0)
        replace_unconfirmed=(self.mission_profile.get('scan_finish_unconfirmed')
            and self.shared_detection_info.get('active_panorama_view_id')
            and not self.shared_detection_info.get('pending_appearance_match')
            and observation_priority>self.shared_detection_info.get('pending_observation_priority',-1))
        if verification.get('verification_error'):
            active.last_inspected = None
        if verification['match'] and verification['confidence'] >= self.mission_profile['verification_confidence']:
            self.shared_detection_info['pending_candidate'] = candidate['point']
            self.shared_detection_info['pending_candidate_extent_m'] = candidate.get('tracking_extent_m',candidate.get('extent_m'))
            self.shared_detection_info['pending_candidate_confidence'] = candidate['confidence']
            self.shared_detection_info['pending_candidate_at'] = time.monotonic()
            self.shared_detection_info['pending_candidate_expires_at'] = time.monotonic()+self.mission_profile.get('candidate_observation_timeout_s', 45)
            self.shared_detection_info['pending_appearance_match'] = True
            self.shared_detection_info['pending_reference_position']=active.views[0]['position']
            self.shared_detection_info['pending_reference_candidate']=candidate['point']
            self.shared_detection_info['pending_reference_orientation']=active.views[0].get('camera_orientation')
        elif ((may_inspect_color_candidate(candidate, view, verification) or
               (self.mission_profile.get('inspect_ambiguous_visual_candidates')
                and verification.get('needs_closer_view') and verification.get('inspection_confidence',verification['confidence']) >= .5
                and candidate.get('proposal_source') in ('grounding_dino', 'vlm_image_region')
                and candidate['confidence'] >= self.mission_profile.get('inspection_detector_min_confidence', .3)
                and np.linalg.norm(np.asarray(candidate['point'])-view['position']) < self.mission_profile.get('candidate_max_range_m', 45)
                and not verification.get('verification_error')))
              and not getattr(active, 'inspection_attempted', False)
              and (not self.shared_detection_info.get('pending_candidate') or replace_unconfirmed)):
            active.inspection_attempted = True
            self.shared_detection_info['pending_candidate'] = candidate['point']
            self.shared_detection_info['pending_candidate_extent_m'] = candidate.get('tracking_extent_m',candidate.get('extent_m'))
            self.shared_detection_info['pending_candidate_confidence'] = candidate['confidence']
            self.shared_detection_info['pending_candidate_at'] = time.monotonic()
            self.shared_detection_info['pending_candidate_expires_at'] = time.monotonic()+self.mission_profile.get('unconfirmed_observation_timeout_s',25)
            self.shared_detection_info['pending_appearance_match'] = False
            self.shared_detection_info['pending_observation_priority']=observation_priority
            self._event('unconfirmed_visual_inspection', candidate=candidate['point'],
                        source=candidate['proposal_source'], expires_in_s=self.mission_profile.get('unconfirmed_observation_timeout_s',25))
        self.shared_detection_info['candidate_confirmations'] = max(len(t.views) for t in tracks)
        self.shared_detection_info['last_candidate_verification'] = verification
        pending=self.shared_detection_info.get('pending_candidate')
        if (pending is not None and not self.shared_detection_info.get('pending_appearance_match')
            and np.linalg.norm(np.asarray(pending)-candidate['point'])<5
            and candidate.get('depth_wall_support',{}).get('supported')):
            old=self.shared_detection_info.get('pending_geometry_reference')
            if not old or np.linalg.norm(np.asarray(old['candidate'])-candidate['point'])>=5:
                self.shared_detection_info['pending_geometry_reference']={
                    'candidate':candidate['point'],'position':view['position'],
                    'orientation':view.get('camera_orientation'),'captured_at':captured_at}
                self._event('structural_observation_reference_saved',candidate=candidate['point'],view=view,
                            note='Observation hypothesis only; not an appearance confirmation')
        self._event('candidate_verified', **verification, confirmations=len(active.views), captured_at=captured_at,
                    view=view, candidate=candidate['point'])
        print('[Detection] Appearance check:', verification, flush=True)
        if confirmed:
            self._event('target_confirmed', candidate=candidate['point'], views=active.views,
                        depth_wall_evidence=getattr(active,'depth_wall_evidence',None))
            return np.asarray(candidate['point'])
        return None

    def _detection_process(self):
        if not self.pose_ready.wait(self.startup_timeout):
            raise TimeoutError("Action worker did not initialize AirSim")
        detection_dino_processor = AutoProcessor.from_pretrained(DINO_MODEL_DIR)
        detector_device = (self.mission_profile or {}).get('detector_device', DEVICE)
        detection_dino_model = AutoModelForZeroShotObjectDetection.from_pretrained(DINO_MODEL_DIR).to(detector_device)
        self.shared_detection_info['detector_device'] = detector_device
        print("[Detection] Models loaded.")

        detection_client = airsim_client()
        detection_client.confirmConnection()
        detector_fov = detection_client.simGetCameraInfo('0').fov
        self.detector_ready.set()
        k = 0
        track = None
        if self.mission_profile is not None and not self.mission_profile.get('paper_protocol', False):
            from uav_search.mission import CandidateTrack
            track = CandidateTrack(self.mission_profile)
        tracks = [track] if track is not None else []
        ground_height = None
        verifier = None
        negative_cache = []
        last_localized_view = None
        last_localized_at = -float('inf')
        last_localized_position = None
        if track is not None and self.mission_profile.get('async_verification'):
            from uav_search.async_verification import AsyncCandidateVerifier
            from uav_search.mission import verify_candidate
            from functools import partial
            verify = partial(verify_candidate, require_attributes=self.mission_profile.get('verify_required_attributes', False),
                inspection_recheck=self.mission_profile.get('inspection_recheck',False))
            verifier = AsyncCandidateVerifier(verify, self.mission_profile.get('verification_workers', 2),
                capacity=self.mission_profile.get('verification_queue_capacity'),
                use_sensor_context=self.mission_profile.get('verification_sensor_context',False))

        while True:
            with self.detection_lock:
                if self.shared_detection_info['terminated']:
                    break
            if verifier is not None:
                grounded = None
                for result in verifier.poll():
                    if time.monotonic()-result['captured_at'] > self.mission_profile.get('verification_max_age_s', 30):
                        result['track'].last_inspected = None
                        self._event('stale_verification_discarded', captured_at=result['captured_at'])
                        continue
                    verification = result['verification']
                    point = self._complete_appearance_check(result['image'], result['candidate'],
                        verification, result['track'], result['view'], tracks, result['captured_at'])
                    if point is not None:
                        grounded = point
                    if (not verification['match'] and verification['confidence'] >= .9
                            and not verification.get('needs_closer_view') and not verification.get('verification_error')):
                        negative_cache.append((np.asarray(result['candidate']['point']), time.monotonic(), result['view']))
                self.shared_detection_info['verification_pending'] = len(verifier.pending)
                if grounded is not None:
                    with self.detection_lock:
                        self.shared_detection_info['detected_position'][:] = grounded.tolist()
                        self.shared_detection_info['detection_success'] = True
                    break
            
            capture_view_id = self.shared_detection_info.get('active_panorama_view_id', 0)
            captured_at = time.monotonic()
            pil_image, depth_image, camera_position, camera_orientation, _, _ = get_images(detection_client)
            if capture_view_id != self.shared_detection_info.get('active_panorama_view_id', 0):
                capture_view_id = 0
            camera_fov = detector_fov

            options = {}
            if self.mission_profile:
                if self.mission_profile.get('detector_ground_filter'):
                    from uav_search.visual_candidates import visible_ground_height
                    estimate = visible_ground_height(depth_image, camera_position, camera_orientation, camera_fov)
                    if estimate is not None:
                        ground_height = estimate if ground_height is None else max(ground_height, estimate)
                        self.shared_detection_info['observed_ground_height'] = ground_height
                options = {'box_threshold': self.mission_profile.get('detector_box_threshold'),
                           'prompt_labels': self.mission_profile.get('detector_prompt_labels'),
                           'text_threshold': self.mission_profile.get('detector_text_threshold'),
                           'color_hint': self.mission_profile.get('detector_color_hint'),
                           'color_min_drop_m': self.mission_profile.get('detector_color_min_drop_m'),
                           'color_ground_height': ground_height,
                           'max_extent_m': self.mission_profile.get('candidate_max_extent_m'),
                           'max_candidates': self.mission_profile.get('detector_max_candidates', 3)}
            detection = detection_test(detection_dino_processor, detection_dino_model, pil_image, depth_image,
                camera_fov, camera_position, camera_orientation, self.object_name, return_details=track is not None, **options)
            point_world = detection
            if track is not None:
                point_world = None
                candidates = detection if isinstance(detection, list) else ([detection] if detection else [])
                tracked=None
                pending_memory=self.shared_detection_info.get('pending_candidate')
                if (capture_view_id and self.mission_profile.get('scan_finish_unconfirmed')
                    and not self.shared_detection_info.get('pending_appearance_match')):
                    pending_memory=None
                if pending_memory is not None and self.mission_profile.get('track_visual_candidates'):
                    from uav_search.visual_tracking import project_visual_candidate
                    tracked=project_visual_candidate(pending_memory,
                        self.shared_detection_info.get('pending_candidate_extent_m'),
                        self.shared_detection_info.get('pending_candidate_confidence',.4),
                        pil_image.size,depth_image,camera_fov,camera_position,camera_orientation,self.object_name,
                        max_extent=self.mission_profile.get('candidate_max_extent_m',6))
                    if tracked:
                        candidates=[tracked]+[c for c in candidates if np.linalg.norm(np.asarray(c['point'])-pending_memory)<5]
                        self._event('visual_candidate_tracked',candidate=tracked,captured_at=captured_at)
                if self.mission_profile.get('vlm_localization'):
                    moved = (last_localized_position is None or
                             np.linalg.norm(camera_position.to_numpy_array()-last_localized_position) >= 3)
                    should_localize = (not self.shared_detection_info.get('confirming_reference_view') and tracked is None
                                       and ((capture_view_id and capture_view_id != last_localized_view)
                                       or moved or time.monotonic()-last_localized_at >= 12)
                                       )
                    if should_localize:
                        from uav_search.visual_localization import locate_regions, ground_regions
                        import httpx
                        try:
                            regions = locate_regions(pil_image, self.object_description,
                                multiscale=self.mission_profile.get('vlm_multiscale',False))
                            candidates += ground_regions(regions, pil_image.size, depth_image, camera_fov,
                                camera_position, camera_orientation, self.object_name)
                            self._event('visual_regions_proposed', candidates=candidates, captured_at=captured_at,
                                        panorama_view_id=capture_view_id)
                        except (httpx.HTTPError, ValueError, KeyError) as exc:
                            if isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code in (401,403):
                                raise
                            self._event('visual_localization_unavailable', error_type=type(exc).__name__)
                        last_localized_view, last_localized_at = capture_view_id, time.monotonic()
                        last_localized_position = camera_position.to_numpy_array()
                pending_point = self.shared_detection_info.get('pending_candidate')
                if (capture_view_id and self.mission_profile.get('scan_finish_unconfirmed')
                    and not self.shared_detection_info.get('pending_appearance_match')):
                    pending_point=None
                if self.shared_detection_info.get('confirming_reference_view') and pending_point is not None:
                    candidates=[c for c in candidates if np.linalg.norm(np.asarray(c['point'])-pending_point)<5]
                max_extent=self.mission_profile.get('candidate_max_extent_m')
                if max_extent:
                    admissible=[]
                    for candidate in candidates:
                        if max(candidate.get('extent_m',[float('inf')]))>max_extent:
                            self._event('candidate_size_rejected',candidate=candidate['point'],
                                extent_m=candidate.get('extent_m'),limit_m=max_extent)
                        else:
                            admissible.append(candidate)
                    candidates=admissible
                if self.mission_profile.get('require_depth_walls'):
                    from uav_search.visual_tracking import depth_wall_support
                    admissible=[]
                    for candidate in candidates:
                        support=depth_wall_support(pil_image,candidate['box'],depth_image,camera_fov,
                            camera_position,camera_orientation,candidate['point'])
                        candidate['depth_wall_support']=support
                        if (candidate.get('color_hint')=='green' and support['vertical_pixels']<1):
                            self._event('color_candidate_without_vertical_surface',candidate=candidate['point'])
                            continue
                        retained=any(getattr(t,'depth_wall_evidence',None) and np.linalg.norm(
                            np.asarray(t.depth_wall_evidence['point'])-candidate['point'])<=self.mission_profile.get('confirmation_position_tolerance_m',5)
                            for t in tracks)
                        if support['clearly_without_walls'] and not retained:
                            self._event('candidate_structure_rejected',candidate=candidate['point'],support=support)
                        else:
                            admissible.append(candidate)
                    candidates=admissible
                if verifier is not None and pending_point is not None:
                    candidates.sort(key=lambda candidate:(np.linalg.norm(np.asarray(candidate['point'])-pending_point)>5,
                        candidate.get('proposal_source')!='grounding_dino',
                        np.linalg.norm(np.asarray(candidate['point'])-pending_point)))
                elif self.mission_profile.get('detector_color_hint')=='green':
                    candidates.sort(key=lambda c:(c.get('depth_wall_support',{}).get('vertical_fraction',0),
                        c.get('confidence',0)),reverse=True)
                for candidate in candidates:
                    from uav_search.mission import CandidateTrack, verify_candidate, save_candidate, may_inspect_color_candidate
                    _, _, yaw = airsim.to_eularian_angles(camera_orientation)
                    view = {'position': camera_position.to_numpy_array().tolist(), 'yaw_deg': float(np.degrees(yaw)),
                            'candidate_extent_m':candidate.get('extent_m'),
                            'camera_orientation':{k:float(getattr(camera_orientation,k)) for k in ['w_val','x_val','y_val','z_val']}}
                    if verifier is not None:
                        from uav_search.async_verification import negative_cache_hit
                        negative_cache = [(point, stamp, old_view) for point, stamp, old_view in negative_cache if time.monotonic()-stamp < 180]
                        if negative_cache_hit(negative_cache, candidate['point'], view):
                            self.shared_detection_info['negative_cache_hits'] = self.shared_detection_info.get('negative_cache_hits', 0)+1
                            continue
                        if len(verifier.pending) >= verifier.capacity:
                            continue
                        if (len(verifier.pending)>=max(self.mission_profile.get('verification_workers',2),verifier.capacity//2)
                            and not candidate.get('depth_wall_support',{}).get('vertical_pixels')):
                            continue
                    _, _, yaw = airsim.to_eularian_angles(camera_orientation)
                    view = {'position': camera_position.to_numpy_array().tolist(), 'yaw_deg': float(np.degrees(yaw)),
                            'candidate_extent_m':candidate.get('extent_m'),
                            'camera_orientation':{k:float(getattr(camera_orientation,k)) for k in ['w_val','x_val','y_val','z_val']}}
                    active = next((t for t in tracks if t.point is not None and np.linalg.norm(
                        np.asarray(candidate['point'])-t.point) <= self.mission_profile['candidate_cluster_radius_m']), None)
                    if active is None:
                        active = CandidateTrack(self.mission_profile)
                        tracks.append(active)
                    if candidate.get('depth_wall_support',{}).get('supported'):
                        active.depth_wall_evidence={'point':candidate['point'],'view':view,'captured_at':captured_at,
                            'support':candidate['depth_wall_support'],'box':candidate['box']}
                        self._event('candidate_walls_observed',**active.depth_wall_evidence)
                    candidate['verification_sensor_context']={
                        'initial_candidate_region_span_m':candidate.get('tracking_extent_m',candidate.get('extent_m')),
                        'current_region_span_m':candidate.get('extent_m'),
                        'camera_to_candidate_distance_m':float(np.linalg.norm(np.asarray(candidate['point'])-view['position'])),
                        'current_green_surface_depth_normals':candidate.get('depth_wall_support'),
                        'retained_same_candidate_wall_support':getattr(active,'depth_wall_evidence',{}).get('support')}
                    if active.should_inspect(candidate['point'], view):
                        if verifier is not None:
                            verifier.submit(pil_image, candidate, view, active, self.object_description, captured_at)
                            self._event('candidate_verification_queued', candidate=candidate['point'],
                                        captured_at=captured_at, view=view)
                            continue
                        verification = verify_candidate(pil_image, candidate['box'], self.object_description)
                        point_world = self._complete_appearance_check(
                            pil_image, candidate, verification, active, view, tracks, captured_at)
                        if point_world is not None:
                            break

            if point_world is not None:
                with self.detection_lock:
                    if not self.shared_detection_info['detection_success']:
                        self.shared_detection_info['detection_success'] = True
                        self.shared_detection_info['detected_position'][:] = [float(p) for p in point_world]
                        print(f"[Detection] Target '{self.object_name}' found at {point_world}")

            print(f"[Detection] Cycle {k} Done.")
            k += 1
            self.shared_detection_info['detection_cycles'] = k
            if capture_view_id:
                self.shared_detection_info['processed_panorama_view_id'] = capture_view_id
            self._event('detector_cycle', cycle=k, panorama_view_id=capture_view_id)
            time.sleep(2)
        if verifier is not None:
            verifier.close()
        print("[Detection] Process terminating.")

    def _planning_process(self):
        if not self.pose_ready.wait(self.startup_timeout):
            raise TimeoutError("Action worker did not initialize AirSim")
        print("[Planning] Loading models...")
        dino_processor = AutoProcessor.from_pretrained(DINO_MODEL_DIR)
        dino_model = AutoModelForZeroShotObjectDetection.from_pretrained(DINO_MODEL_DIR).to(DEVICE)
        sam_processor = SamProcessor.from_pretrained(SAM_MODEL_DIR)
        sam_model = SamModel.from_pretrained(SAM_MODEL_DIR).to(DEVICE)
        print("[Planning] Models loaded.")

        planning_client = airsim_client()
        planning_client.confirmConnection()
        planning_fov = planning_client.simGetCameraInfo('0').fov
        j = 0
        delay_injected = False

        while True:
            with self.detection_lock:
                if self.shared_detection_info['terminated'] or (self.shared_detection_info['detection_success'] and self.map_ready.is_set()):
                    break
            
            self.shared_detection_info['planning_busy'] = True
            self._event('semantic_cycle_started', cycle=j)
            if self.mission_profile is not None and j == self.mission_profile.get('semantic_delay_cycle', -1) and not delay_injected:
                delay_injected = True
                delay = self.mission_profile['semantic_delay_seconds']
                self.shared_detection_info['semantic_delay_active'] = True
                self.shared_detection_info['semantic_delay_until'] = time.monotonic() + delay
                self._event('semantic_delay_started', seconds=delay)
                deadline = time.monotonic() + delay
                while time.monotonic() < deadline:
                    if self.shared_detection_info['terminated']:
                        return
                    time.sleep(.2)
                self.shared_detection_info['semantic_delay_active'] = False
                self._event('semantic_delay_finished')
            pil_image, depth_image, camera_position, camera_orientation, _, rgb_base64 = get_images(planning_client)
            camera_fov = planning_fov
            
            result_dict, attraction_scores = grounded_sam(None, None, dino_processor, dino_model, sam_processor, sam_model, pil_image, rgb_base64, self.object_description)

            if not result_dict["success"]:
                self.shared_detection_info['planning_busy'] = False
                self.shared_detection_info['semantic_frame_failures'] = self.shared_detection_info.get('semantic_frame_failures', 0) + 1
                self._event('semantic_frame_unavailable', error=result_dict.get('error', 'invalid perception result'))
                print("[Planning] Grounded-SAM failed, skipping this frame.")
                time.sleep(1)
                continue

            with self.data_lock:
                attraction_map = np.frombuffer(self.shared_maps['attraction_map_buffer'], dtype=np.float32).reshape((*ATTRACTION_MAP_SIZE, 2))
                exploration_map = np.frombuffer(self.shared_maps['exploration_map_buffer'], dtype=np.float32).reshape(ATTRACTION_MAP_SIZE)

            added_masks = add_masks(result_dict["masks"])
            prepared_masks = downsample_masks(added_masks, target_shape=depth_image.shape)
            state = planning_client.getMultirotorState()
            uav_pose = self._update_uav_pose_from_airsim(state)
            update_function = map_update_simple if self.map_mode == "source" else map_update
            update_args = (attraction_map, exploration_map, prepared_masks, attraction_scores, self.start_position, depth_image, camera_fov, camera_position, camera_orientation, uav_pose["orientation"])
            if self.map_mode != "source":
                update_args = update_args[:-1]
            new_attraction_map, new_exploration_map, _ = update_function(*update_args)

            with self.data_lock:
                self.shared_maps['attraction_map_buffer'] = new_attraction_map.tobytes()
                self.shared_maps['exploration_map_buffer'] = new_exploration_map.tobytes()
                self.shared_detection_info['map_version'] = j + 1
                self.shared_detection_info['last_map_at'] = time.monotonic()

            semantics = {"labels": result_dict["labels"], "attraction_scores": attraction_scores,
                         "instances_per_label": [len(group) for group in result_dict["masks"]]}
            self.shared_detection_info['latest_semantics'] = semantics
            with open(os.path.join(self.log_dir, "latest_semantics.json"), "w") as handle:
                json.dump(semantics, handle, indent=2)
            pil_image.save(os.path.join(self.log_dir, "latest_rgb.png"))
            np.savez_compressed(os.path.join(self.log_dir, "latest_maps.npz"),
                                attraction=new_attraction_map, exploration=new_exploration_map,
                                obstacle=np.frombuffer(self.shared_maps['obstacle_map_buffer'], dtype=np.float32).reshape(OBSTACLE_MAP_SIZE))
            self.shared_detection_info['planning_cycles'] = j + 1
            self.shared_detection_info['planning_busy'] = False
            self._event('semantic_map_committed', version=j + 1,
                        occupied=int(np.count_nonzero(new_attraction_map[..., 0])),
                        observer=camera_position.to_numpy_array().tolist())
            from uav_search.trace import emit
            emit('map_commit', version=j+1, labels=result_dict['labels'], attraction_scores=attraction_scores,
                 prepared_masks=prepared_masks, depth=depth_image, fov=camera_fov,
                 camera_position=camera_position, camera_orientation=camera_orientation,
                 attraction=new_attraction_map, exploration=new_exploration_map,
                 start_position=self.start_position, map_mode=self.map_mode)
            self.map_ready.set()
            print(f"[Planning] Cycle {j} Done.", flush=True)
            j += 1
        print("[Planning] Process terminating.")

    def _worker(self, method_name):
        import torch
        import traceback
        torch.set_num_threads(2)
        try:
            getattr(self, method_name)()
        except BaseException:
            self.shared_detection_info["worker_error"] = traceback.format_exc()
            self.shared_detection_info["terminated"] = True
            raise

    def run(self):
        processes = [multiprocessing.Process(target=self._worker, args=(method,), name=name)
                     for method, name in [("_action_process", "Action"),
                                          ("_planning_process", "Planning"),
                                          ("_detection_process", "Detection")]]
        failure = None
        recorder = None
        telemetry = None
        started = time.monotonic()
        try:
            for process in processes:
                process.start()
            if self.mission_profile and self.mission_profile.get('performance_metrics'):
                from uav_search.performance import FlightTelemetry
                telemetry = FlightTelemetry(self)
                telemetry.start()
            if self.record_demo:
                from uav_search.demo import DemoRecorder
                recorder = DemoRecorder(self)
                recorder.start()
            while processes[0].is_alive():
                if telemetry is not None and telemetry.error:
                    raise RuntimeError(f'Flight telemetry failed: {telemetry.error}')
                if recorder is not None and recorder.error:
                    raise RuntimeError(f"Demo recorder failed: {recorder.error}")
                if "worker_error" in self.shared_detection_info:
                    raise RuntimeError(self.shared_detection_info["worker_error"])
                if time.monotonic() - started > self.startup_timeout + self.max_steps * 30:
                    raise TimeoutError("Episode exceeded its wall-clock limit")
                time.sleep(0.5)
            if processes[0].exitcode != 0:
                raise RuntimeError(self.shared_detection_info.get("worker_error", "Action worker failed"))
        except BaseException as exc:
            failure = exc
        finally:
            self.shared_detection_info["terminated"] = True
            for process in processes:
                if process.pid is None:
                    continue
                process.join(timeout=5)
                if process.is_alive():
                    process.terminate()
                    process.join(timeout=5)
                if process.is_alive():
                    process.kill()
                    process.join()
            if recorder is not None:
                try:
                    recorder.stop()
                except Exception as exc:
                    if failure is None:
                        failure = exc
            if telemetry is not None:
                try:
                    telemetry.stop()
                except Exception as exc:
                    if failure is None:
                        failure = exc
            if failure is None and "worker_error" in self.shared_detection_info:
                failure = RuntimeError(self.shared_detection_info["worker_error"])
            if self.map_ready.is_set():
                np.savez_compressed(os.path.join(self.log_dir, "latest_maps.npz"),
                    attraction=np.frombuffer(self.shared_maps['attraction_map_buffer'], dtype=np.float32).reshape((*ATTRACTION_MAP_SIZE, 2)),
                    exploration=np.frombuffer(self.shared_maps['exploration_map_buffer'], dtype=np.float32).reshape(ATTRACTION_MAP_SIZE),
                    obstacle=np.frombuffer(self.shared_maps['obstacle_map_buffer'], dtype=np.float32).reshape(OBSTACLE_MAP_SIZE))
            status = dict(self.shared_detection_info)
            status.pop("detected_position", None)
            with open(os.path.join(self.log_dir, "runtime_status.json"), "w") as handle:
                json.dump(status, handle, indent=2)
            try:
                client = airsim_client()
                client.reset()
                client.armDisarm(False)
                client.enableApiControl(False)
            finally:
                self.manager.shutdown()
        if failure is not None:
            raise failure
        return self.log_file

def wait_for_airsim_ready(timeout_sec=120):
    time.sleep(10)
    start_time = time.time()
    while time.time() - start_time < timeout_sec:
        try:
            print("Waiting for AirSim to become ready...")
            client = airsim_client()
            client.confirmConnection()
            print("AirSim connection confirmed.")
            time.sleep(2)
            return True
        except:
            print("Connection failed, retrying in 5 seconds...")
            time.sleep(5)
    print("Error: AirSim did not become ready within the timeout period.")
    return False

class ExperimentRunner:
    def __init__(self, tasks_file, map_scripts_config, base_log_dir="experiment_logs", max_steps=200, map_mode="source", startup_timeout=300):
        self.tasks_file = tasks_file
        self.map_scripts = map_scripts_config
        self.base_log_dir = base_log_dir
        self.tasks = []
        self.current_map_name = None
        self.airsim_process = None
        os.makedirs(self.base_log_dir, exist_ok=True)

    def load_tasks(self):
        with open(self.tasks_file, 'r') as f:
            self.tasks = json.load(f)
        print(f"Successfully loaded {len(self.tasks)} tasks from {self.tasks_file}")

    def _manage_airsim_map(self, target_map_name):
        if target_map_name == self.current_map_name and self.airsim_process and self.airsim_process.poll() is None:
            print(f"Map '{target_map_name}' is already running.")
            return True

        print(f"Switching map... Current: '{self.current_map_name}', Target: '{target_map_name}'")

        if self.airsim_process:
            self.cleanup()

        script_path = self.map_scripts.get(target_map_name)
        if not script_path:
            print(f"Error: No launch script found for map: {target_map_name}")
            return False
        
        print(f"Launching new AirSim process for map '{target_map_name}'...")
        launch_command = ['bash', script_path, '-RenderOffscreen', '-NoSound', '-NoVSync', '-GraphicsAdapter=0']
        self.airsim_process = subprocess.Popen(launch_command, start_new_session=True)
        self.current_map_name = target_map_name
        
        return wait_for_airsim_ready()

    def run_all_experiments(self):
        self.load_tasks()
        
        try:
            for task in self.tasks:
                task_id = task['task_id']
                map_name = task['map']
                
                print("\n" + "="*50)
                print(f"STARTING TASK {task_id}: Find '{task['object_name']}' in map '{map_name}'")
                print("="*50)

                if not self._manage_airsim_map(map_name):
                    print(f"Failed to launch map {map_name}. Skipping task {task_id}.")
                    continue

                start_pos_list = task['start_position']
                target_pos_list = task['object_position']
                exp_start_position = airsim.Vector3r(start_pos_list[0], start_pos_list[1], start_pos_list[2])
                exp_target_position = airsim.Vector3r(target_pos_list[0], target_pos_list[1], target_pos_list[2])

                agent = UAVSearchAgent(
                    start_position=exp_start_position,
                    target_position=exp_target_position,
                    object_name=task['object_name'],
                    object_description=task['description'],
                    log_dir=self.base_log_dir
                )
                agent.run()

                print(f"TASK {task_id} COMPLETED.")
                time.sleep(5)

        except Exception as e:
            print(f"An unexpected error occurred during experiments: {e}")
        finally:
            print("All experiments finished. Cleaning up...")
            self.cleanup()

    def cleanup(self):
        if self.airsim_process and self.airsim_process.poll() is None:
            print(f"Attempting to terminate AirSim process group with PGID: {os.getpgid(self.airsim_process.pid)}")
            try:
                pgid = os.getpgid(self.airsim_process.pid)
                os.killpg(pgid, signal.SIGTERM)
                self.airsim_process.wait(timeout=10)
                print("Process group terminated gracefully.")
                time.sleep(2)
                os.killpg(pgid, signal.SIGTERM)
                time.sleep(1)
            except subprocess.TimeoutExpired:
                print("Process group did not terminate gracefully, forcing kill (SIGKILL).")
                pgid = os.getpgid(self.airsim_process.pid)
                os.killpg(pgid, signal.SIGKILL)
                self.airsim_process.wait()
                print("Process group killed.")
            except ProcessLookupError:
                print("Process was already gone before termination signal could be sent.")
            except Exception as e:
                print(f"An error occurred while closing the process group: {e}")
        self.airsim_process = None
        self.client = None
        time.sleep(7)
        print("Environment closed.")

if __name__ == "__main__":
    MAP_SCRIPTS_CONFIG = {
        "BrushifyUrban": "BrushifyUrban/BrushifyUrban.sh",
        "CabinLake": "CabinLake/CabinLake.sh",
        "DownTown": "DownTown/DownTown_test1.sh",
        "Neighborhood": "Neighborhood/NewNeighborhood.sh",
        "Slum": "Slum/Slum_test1.sh",
        "UrbanJapan": "UrbanJapan/UrbanJapan.sh",
        "Venice": "Venice/Vinice_test1.sh",
        "WesternTown": "WesternTown/WesternTown_test1.sh",
        "WinterTown": "WinterTown/WinterTown_test1.sh",
        "Barnyard": "Barnyard/Barnyard_test1.sh",
        "CityStreet": "CityStreet/CleanCityStreet.sh",
        "NYC": "NYC/NYC1950.sh"
    }

    TASKS_JSON_PATH = "uav_search/task_map/val_tasks.json"
    
    BASE_LOG_DIR = "all4_experiment_logs"

    if not os.path.exists(TASKS_JSON_PATH):
        print(f"Error: Tasks file not found at {TASKS_JSON_PATH}")
    else:
        runner = ExperimentRunner(
            tasks_file=TASKS_JSON_PATH,
            map_scripts_config=MAP_SCRIPTS_CONFIG,
            base_log_dir=self.base_log_dir
        )
        runner.run_all_experiments()

