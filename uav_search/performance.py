"""Sample actual flight and evaluate a completed episode, separately from control."""
import json
from pathlib import Path
import threading
import time

import numpy as np

from uav_search.config import airsim_client


class FlightTelemetry:
    def __init__(self, agent, hz=10):
        self.agent = agent
        self.period = 1 / hz
        self.stop_event = threading.Event()
        self.error = None
        self.thread = threading.Thread(target=self._sample, name='FlightTelemetry', daemon=True)

    def start(self):
        self.thread.start()

    def stop(self):
        self.stop_event.set()
        self.thread.join(timeout=20)
        if self.thread.is_alive() or self.error:
            raise RuntimeError(self.error or 'Flight telemetry did not stop')

    def _sample(self):
        try:
            while not self.agent.pose_ready.wait(.2):
                if self.stop_event.is_set():
                    return
            client = airsim_client()
            started = time.monotonic()
            with (Path(self.agent.log_dir) / 'flight_telemetry.jsonl').open('w') as stream:
                while True:
                    tick = time.monotonic()
                    state = client.getMultirotorState()
                    collision = client.simGetCollisionInfo()
                    stream.write(json.dumps({'time': tick, 'elapsed_s': tick-started,
                        'position': state.kinematics_estimated.position.to_numpy_array().tolist(),
                        'collision': bool(collision.has_collided),
                        'collision_timestamp': int(collision.time_stamp)}) + '\n')
                    stream.flush()
                    if self.agent.shared_detection_info['terminated'] or self.stop_event.wait(max(0, self.period - (time.monotonic()-tick))):
                        break
        except Exception as exc:
            self.error = str(exc)


def navigation_metrics(samples, target, reference_distance, confirmed, threshold=10):
    if len(samples) < 2:
        raise ValueError('Insufficient actual trajectory samples')
    positions = np.array([sample['position'] for sample in samples])
    distances = np.linalg.norm(positions - target, axis=1)
    segments = np.linalg.norm(np.diff(positions, axis=0), axis=1)
    path_length = float(segments.sum())
    collision_ids = {sample['collision_timestamp'] for sample in samples if sample['collision']}
    collided = any(sample['collision'] for sample in samples)
    # AirSim can update contact timestamps each physics tick while has_collided
    # stays latched. Those timestamps are not independent collision episodes.
    collision_onsets = sum(sample['collision'] and (i == 0 or not samples[i-1]['collision'])
                           for i, sample in enumerate(samples))
    stopped_near_target = bool(distances[-1] < threshold)
    completed = bool(confirmed and stopped_near_target and not collided)
    safe_index = next((i for i, sample in enumerate(samples) if sample['collision']), len(samples))
    straight = float(np.linalg.norm(positions[0] - target))
    reference_spl = (float(completed * reference_distance / max(reference_distance, path_length))
                     if reference_distance is not None else None)
    return {'task_complete': completed, 'target_confirmed': bool(confirmed),
        'navigation_success': stopped_near_target, 'success_distance_m': threshold,
        'navigation_error_m': float(distances[-1]), 'closest_distance_m': float(distances.min()),
        'oracle_success': bool(distances.min() < threshold), 'actual_path_length_m': path_length,
        'reference_geodesic_distance_m': reference_distance, 'spl_reference': reference_spl,
        'euclidean_lower_bound_m': straight,
        'spl_euclidean_proxy': float(completed * straight / max(straight, path_length)),
        'collision_free': not collided, 'collision_events': collision_onsets,
        'collision_event_count_is_lower_bound': True,
        'collision_timestamps_observed': len(collision_ids),
        'collision_free_distance_m': float(segments[:max(0, safe_index-1)].sum()),
        'flight_elapsed_s': samples[-1]['time'] - samples[0]['time'],
        'telemetry_samples': len(samples),
        'telemetry_mean_interval_s': float(np.diff([sample['time'] for sample in samples]).mean())}


def write_performance_report(directory):
    from html import escape
    directory = Path(directory)
    task = json.loads((directory / 'task.json').read_text())
    profile = json.loads((directory / 'mission_profile.json').read_text())
    paper_protocol = profile.get('paper_protocol', False)
    status = json.loads((directory / 'runtime_status.json').read_text())
    run_config = json.loads((directory / 'run_config.json').read_text())
    samples = [json.loads(line) for line in (directory / 'flight_telemetry.jsonl').read_text().splitlines()]
    result = navigation_metrics(samples, np.array(task['object_position']),
        profile.get('reference_geodesic_distance_m', task.get('geodesic_distance')),
        status['detection_success'], profile.get('success_distance_m', 10))
    events = [json.loads(line) for line in (directory / 'mission_events.jsonl').read_text().splitlines()]
    historical_appearance = bool(profile.get('verification_confidence')) and not any(
        event['kind'] == 'candidate_grounding_assessed' for event in events)
    verification_latencies = [event['time']-event['captured_at'] for event in events
        if event['kind']=='candidate_verified' and event.get('captured_at') is not None]
    times = [event['time'] for event in events if event['kind'] == 'action_selected']
    intervals = np.diff(times)
    logs = sorted(directory.glob('experiment_*.json'))
    missing_reason = 'development_interrupted' if status.get('development_interruption') else 'worker_error'
    episode = json.loads(logs[-1].read_text()) if logs else {'step_data': [], 'episode_summary': {'termination_reason': missing_reason}}
    decisions = [step['step_duration'] for step in episode['step_data']]
    completed = {event['step'] for event in events if event['kind']=='action_completed'}
    choices = [event for event in events if event['kind']=='action_selected' and event['step'] in completed]
    event_sources_known = bool(choices) and all('action_source' in event for event in choices)
    result.update({'controller': profile.get('controller', 'ppo'), 'episode_count': 1,
        'task_split': profile.get('task_split', 'official_validation'),
        'map_mode': run_config.get('map_mode'),
        'detector_device': status.get('detector_device', run_config.get('device')),
        'navigation_device': run_config.get('device'), 'qwen_model': run_config.get('qwen_model'),
        'termination_reason': episode['episode_summary']['termination_reason'],
        'control_steps': len(decisions) if logs else sum(event['kind'] == 'action_completed' for event in events),
        'policy_actions': sum(step.get('action_source', 'ppo') == 'ppo' for step in episode['step_data']) if logs else (sum(e['action_source']=='ppo' for e in choices) if event_sources_known else None),
        'inspection_steps': sum(step.get('action_source') == 'candidate_inspection' for step in episode['step_data']) if logs else (sum(e['action_source']=='candidate_inspection' for e in choices) if event_sources_known else None),
        'semantic_guidance_steps': sum(step.get('action_source') == 'semantic_memory_guidance' for step in episode['step_data']) if logs else (sum(e['action_source']=='semantic_memory_guidance' for e in choices) if event_sources_known else None),
        'camera_fov_degrees': status.get('camera_fov_degrees', 90),
        'collision_camera': status.get('collision_camera', '0'),
        'observed_ground_height_m': status.get('observed_ground_height'),
        'mean_action_interval_s': float(intervals.mean()) if len(intervals) else None,
        'p95_action_interval_s': float(np.quantile(intervals, .95)) if len(intervals) else None,
        'mean_decision_compute_s': float(np.mean(decisions)) if decisions else None,
        'p95_decision_compute_s': float(np.quantile(decisions, .95)) if decisions else None,
        'semantic_updates': status['planning_cycles'], 'detector_cycles': status['detection_cycles']})
    result['mean_appearance_verification_latency_s'] = float(np.mean(verification_latencies)) if verification_latencies else None
    result['issued_control_steps'] = len(times)
    result['incomplete_control_steps'] = len(times)-result['control_steps']
    result['appearance_verification_in_background'] = historical_appearance and bool(profile.get('async_verification'))
    result['negative_candidate_cache_hits'] = status.get('negative_cache_hits', 0)
    result['task_complete'] = bool(result['task_complete'] and result['termination_reason'] == 'detection_success' and 'worker_error' not in status)
    result['operational_error'] = status.get('worker_error')
    result['development_interruption'] = status.get('development_interruption')
    result['measurement_source'] = 'Actual AirSim body positions sampled at 10 Hz; target annotation used offline only'
    result['semantic_memory_heading_changes'] = sum(event['kind'] == 'semantic_memory_heading' for event in events)
    result['unconfirmed_inspection_requests'] = sum(event['kind'] == 'unconfirmed_visual_inspection' for event in events)
    result['control_step_budget'] = profile['max_steps']
    # Every loop can add at most one alignment rotation; each panorama adds a
    # hover and restoring/guided rotation, plus the recorded viewing rotations.
    result['motion_command_upper_bound'] = (2*result['control_steps']
        + sum(event['kind'] == 'panorama_view' for event in events)
        + 2*sum(event['kind'] == 'panorama_started' for event in events)
        + (3 if result['target_confirmed'] else 0) + 1)
    if paper_protocol:
        result['navigation_motion_commands'] = result['control_steps'] + (3 if result['target_confirmed'] else 0)
        result['motion_command_upper_bound'] = result['navigation_motion_commands'] + 1
    result['acceptance_checks'] = {
        ('appearance_confirmed' if historical_appearance else 'detector_grounded'): result['target_confirmed'],
        'final_3d_distance_below_threshold': result['navigation_success'],
        'collision_free': result['collision_free'],
        'normal_successful_termination': result['termination_reason'] == 'detection_success' and not result['operational_error'],
        'within_control_step_budget': result['control_steps'] <= profile['max_steps']}
    result['task_complete'] = bool(result['task_complete'] and all(result['acceptance_checks'].values()))
    if not result['task_complete']:
        result['spl_reference'] = 0. if result['reference_geodesic_distance_m'] is not None else None
        result['spl_euclidean_proxy'] = 0.
    (directory / 'performance.json').write_text(json.dumps(result, indent=2))
    plot_trajectory(directory, samples, task, result['success_distance_m'])
    title = '任务完成' if result['task_complete'] else '任务尚未完成'
    rows = ''.join(f'<tr><td>{escape(key)}</td><td>{escape(str(value))}</td></tr>' for key, value in result.items())
    video = '<video controls src="demo.mp4" poster="demo.png"></video>' if (directory / 'recording/timeline.jsonl').exists() else ''
    provenance = '<a href="source_manifest.json">实现与模型指纹</a> · ' if (directory / 'source_manifest.json').exists() else ''
    extensions = ['实时深度动作过滤', '候选观察接近']
    extensions += ['主动俯视扫描'] if profile.get('active_scan_distance_m') else []
    extensions += ['语义记忆航点'] if profile.get('semantic_waypoint_control') else []
    extensions += ['颜色区域候选'] if profile.get('detector_color_hint') else []
    if historical_appearance:
        extensions += ['后台 Qwen 外观复核' if profile.get('async_verification') else '同步 Qwen 外观复核']
        if profile.get('verify_required_attributes'):
            extensions += ['材质、结构和位置证据核对']
    else:
        extensions += ['多视角检测与深度定位']
    method_note = ('本次直接使用发布的 PPO 动作，未启用演示新增的动作过滤、主动扫描、语义航点、颜色候选和 Qwen 外观复核。目标由原阈值 Grounding DINO 定位；使用检测得到的 RGB-D 坐标接近，按实际机体终点验收。保留颜色解码、投影和 API 兼容修正。Qwen 版本、发布权重结构及本机硬件与论文存在差异；这是发布模型的任务复跑，尚不能称为论文性能复现。'
        if paper_protocol else '加载已有 PPO，配置启用'+ '、'.join(extensions)+'。各机制实际触发次数见指标。候选或“需要近看”不是确认。未训练权重，未给控制器标注目标坐标或预设航点。这些工程扩展的性能不能当作原论文策略的复现。')
    confirmation_note = '目标外观确认' if historical_appearance else '开放词汇检测器触发目标定位'
    split_note = ('本例来自作者训练任务文件，只执行推理，未训练或更新权重；它不是测试集泛化性能。'
                  if result['task_split']=='author_rl_tasks_inference_only' else '')
    spl_note = (f"SPL reference 使用任务文件给出的 geodesic_distance（{result['reference_geodesic_distance_m']} m）；未重新计算场景精确自由空间最短路径。"
                if result['reference_geodesic_distance_m'] is not None else '作者此任务文件未提供 geodesic_distance，SPL reference 留空；另列直线下界代理，不作为论文 SPL。')
    if (directory.parent / 'full_task13_evaluation/index.html').exists():
        provenance += '<a href="../full_task13_evaluation/index.html">此前调试记录</a> · '
    (directory / 'performance.html').write_text(f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<title>完整任务性能报告</title><style>body{{max-width:1100px;margin:40px auto;font:17px system-ui;background:#0c1422;color:#dbe6f5;padding:0 24px}}video{{width:100%}}td{{padding:8px;border-bottom:1px solid #345}}a{{color:#72d5e5}}</style>
<h1>{title}：{escape(profile['title_zh'])}</h1><p>{split_note}</p>{video}
<p>{confirmation_note}、最终位置距标注目标小于 {result['success_distance_m']} 米且全程无碰撞，才记为完整任务完成。目标标注坐标仅用于此离线评估，不用于控制。</p>
<img src="trajectory_metrics.png" style="width:100%" alt="Actual flight trajectory and navigation error">
<p>{method_note}</p>
<table>{rows}</table><p>本报告只有 1 次任务记录，不是全基准 SR/OSR。路径来自约 10 Hz 的实际飞行采样，含转向漂移及目标接近过程。
{spl_note}
动作间隔包括执行动作时间；decision compute 仅为障碍更新及策略选择时间，均未把它们当作论文硬件上的时延复现。</p>
<p>control_steps 计 PPO/候选接近的主循环动作，额外的扫描与对准旋转不混入该字段；motion_command_upper_bound 给出包含额外旋转、悬停和最终三段接近的保守命令数上界，不含任务开始前的起飞初始化或结束后的清理。</p>
<p>{provenance}<a href="performance.json">指标 JSON</a> · <a href="demo.html">任务视频</a> · <a href="flight_telemetry.jsonl">原始轨迹</a></p></html>''', encoding='utf-8')
    print('PERFORMANCE:', json.dumps(result, ensure_ascii=False), flush=True)
    return result


def plot_trajectory(directory, samples, task, threshold):
    """Evaluation-only visualization, with annotation isolated from the controller."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle

    positions = np.array([sample['position'] for sample in samples])
    target = np.array(task['object_position'])
    elapsed = np.array([sample['time']-samples[0]['time'] for sample in samples])
    figure, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    axis = axes[0]
    axis.plot(positions[:, 1], positions[:, 0], color='#128c9c', linewidth=1.8, label='Actual trajectory')
    axis.scatter(positions[[0,-1], 1], positions[[0,-1], 0], c=['#2673ce','#d77818'], s=55, zorder=3)
    axis.scatter(target[1], target[0], marker='*', c='#bd3030', s=160, label='Annotated goal (evaluation only)')
    axis.add_patch(Circle((target[1], target[0]), threshold, fill=False, color='#bd3030', linestyle='--', label='10 m XY projection'))
    axis.set(xlabel='East / Y (m)', ylabel='North / X (m)', title='Actual body trajectory')
    axis.axis('equal')
    axis.grid(alpha=.2)
    axis.legend(fontsize=8)
    axes[1].plot(elapsed, np.linalg.norm(positions-target, axis=1), label='3D distance to annotated goal')
    axes[1].axhline(threshold, color='#bd3030', linestyle='--', label='Success threshold')
    axes[1].set(xlabel='Elapsed flight time (s)', ylabel='Navigation error (m)', title='Measured goal distance')
    axes[1].grid(alpha=.2)
    axes[1].legend(fontsize=8)
    figure.savefig(Path(directory) / 'trajectory_metrics.png', dpi=160)
    plt.close(figure)
