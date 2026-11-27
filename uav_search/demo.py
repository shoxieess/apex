"""Record real simulator observations and render an inference demonstration."""
import io
import json
from pathlib import Path
import threading
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from uav_search.config import airsim_client

ACTION_NAMES = ["FORWARD", "TURN LEFT", "TURN RIGHT", "TURN BACK", "ASCEND", "DESCEND"]
MAP_NAMES = ["attraction", "exploration", "obstacle"]


class DemoRecorder:
    """An independent RPC observer; it never commands the drone."""

    def __init__(self, agent, fps=2):
        self.agent = agent
        self.fps = fps
        self.directory = Path(agent.log_dir) / "recording"
        self.directory.mkdir(parents=True, exist_ok=True)
        self.stop_event = threading.Event()
        self.error = None
        self.thread = threading.Thread(target=self._record, name="DemoRecorder", daemon=True)

    def start(self):
        self.thread.start()

    def stop(self):
        self.stop_event.set()
        self.thread.join(timeout=20)
        if self.thread.is_alive():
            raise TimeoutError("Demo recorder did not stop")
        if self.error:
            raise RuntimeError(f"Demo recorder failed: {self.error}")

    def _record(self):
        import airsim
        try:
            while not self.agent.pose_ready.wait(0.2):
                if self.stop_event.is_set():
                    return
            client = airsim_client()
            started = time.monotonic()
            index = 0
            first_semantic_mask = None
            with (self.directory / "timeline.jsonl").open("w") as timeline:
                while not self.stop_event.is_set():
                    tick = time.monotonic()
                    response = client.simGetImages([
                        airsim.ImageRequest("0", airsim.ImageType.Scene, False, True)
                    ])[0]
                    if not response.image_data_uint8:
                        raise RuntimeError("AirSim returned an empty camera frame")
                    image = Image.open(io.BytesIO(response.image_data_uint8)).convert("RGB")
                    state = client.getMultirotorState()
                    position = state.kinematics_estimated.position.to_numpy_array()
                    _, _, yaw = airsim.to_eularian_angles(state.kinematics_estimated.orientation)
                    with self.agent.data_lock:
                        maps = {name: np.frombuffer(self.agent.shared_maps[f"{name}_map_buffer"],
                                                   dtype=np.float32).copy().reshape(
                            (40, 40, 10, 2) if name == "attraction" else (40, 40, 10))
                                for name in MAP_NAMES}
                        info = dict(self.agent.shared_detection_info)
                    info.pop("detected_position", None)
                    last_map = info.get('last_map_at')
                    info['semantic_map_age_s'] = time.monotonic() - last_map if last_map is not None else 0
                    info['semantic_delay_remaining_s'] = max(0, info.get('semantic_delay_until', 0) - time.monotonic())
                    if self.agent.mission_profile is not None:
                        from uav_search.mission import retained_outside_view
                        if first_semantic_mask is None and info.get('planning_cycles', 0):
                            first_semantic_mask = maps['attraction'][..., 0] > 0
                        info['historic_voxels_outside_view'] = 0 if first_semantic_mask is None else retained_outside_view(
                            first_semantic_mask, maps['attraction'], response.camera_position.to_numpy_array(), float(np.degrees(yaw)),
                            self.agent.start_position.to_numpy_array(), response.camera_orientation,
                            fov=info.get('camera_fov_degrees', 90))
                    frame = {"index": index, "elapsed_s": tick - started,
                             "position": position.tolist(), "yaw_deg": float(np.degrees(yaw)),
                             "grid": (np.round((position - self.agent.start_position.to_numpy_array()) / 5)
                                      + [20, 20, 5]).tolist(), "runtime": info}
                    image.save(self.directory / f"{index:05d}.jpg", quality=88)
                    np.savez_compressed(self.directory / f"{index:05d}.npz", **maps)
                    timeline.write(json.dumps(frame) + "\n")
                    timeline.flush()
                    index += 1
                    if info.get("terminated"):
                        break
                    self.stop_event.wait(max(0, 1 / self.fps - (time.monotonic() - tick)))
        except Exception as exc:
            self.error = str(exc)


def demo_evidence(frames, maps, status):
    """Check execution evidence, independent of goal-navigation accuracy."""
    positions = np.array([frame["position"] for frame in frames])
    displacement = float(np.linalg.norm(positions - positions[0], axis=1).max()) if len(positions) else 0
    occupied = {name: int(np.count_nonzero(value[..., 0] if name == "attraction" else value))
                for name, value in maps.items()}
    checks = {
        "real_camera_recorded": len(frames) >= 3,
        "semantic_maps_updated": status.get("planning_cycles", 0) >= 1,
        "all_three_maps_populated": all(occupied.get(name, 0) > 0 for name in MAP_NAMES),
        "ppo_actions_executed": status.get('ppo_actions', status.get("completed_actions", 0)) >= 2,
        "drone_moved_in_simulator": displacement > 1,
        "target_detector_executed": status.get("detection_cycles", 0) >= 1,
        "workers_completed_without_error": "worker_error" not in status,
    }
    if 'policy_inferences_recorded' in status:
        # Guided actions still evaluate PPO. Report that inference separately
        # from commands whose final source was PPO, without relabeling either.
        checks.pop('ppo_actions_executed')
        checks['ppo_inferences_recorded'] = status['policy_inferences_recorded'] >= 2
        checks['control_actions_executed'] = status.get('completed_actions', 0) >= 2
    return {"pipeline_operational": all(checks.values()), "checks": checks,
            "recorded_frames": len(frames), "recorded_seconds": frames[-1]["elapsed_s"] if frames else 0,
            "max_displacement_m": displacement, "populated_voxels": occupied,
            "control_actions": status.get("completed_actions", 0),
            "ppo_actions": status.get('ppo_actions', status.get("completed_actions", 0)),
            "policy_inferences_recorded": status.get('policy_inferences_recorded'),
            "semantic_updates": status.get("planning_cycles", 0),
            "detector_cycles": status.get("detection_cycles", 0)}


def _font(size, bold=False):
    path = Path("/usr/share/fonts/truetype/dejavu") / ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")
    return ImageFont.truetype(str(path), size) if path.exists() else ImageFont.load_default(size=size)


def render_demo(directory):
    """Render recorded RGB, map buffers, action states and measured trajectory."""
    import imageio_ffmpeg
    from matplotlib import colormaps

    directory = Path(directory)
    recording = directory / "recording"
    frames = [json.loads(line) for line in (recording / "timeline.jsonl").read_text().splitlines()]
    if not frames:
        raise RuntimeError("No real simulator frames were recorded")
    status = json.loads((directory / "runtime_status.json").read_text())
    episode_logs = sorted(directory.glob('experiment_*.json'))
    if episode_logs:
        steps = json.loads(episode_logs[-1].read_text())['step_data']
        status['ppo_actions'] = sum(step.get('action_source', 'ppo') == 'ppo' for step in steps)
    trace_streams = list((directory / 'trace').glob('events_*.jsonl'))
    if trace_streams:
        status['policy_inferences_recorded'] = sum(
            '"kind": "policy_decision"' in line
            for stream in trace_streams for line in stream.open())
    with np.load(directory / "latest_maps.npz") as data:
        maps = {name: data[name] for name in MAP_NAMES}
    evidence = demo_evidence(frames, maps, status)
    (directory / "demo_summary.json").write_text(json.dumps(evidence, indent=2))
    task = json.loads((directory / "task.json").read_text())
    config = json.loads((directory / "run_config.json").read_text())
    mission = None
    profile = json.loads((directory / 'mission_profile.json').read_text()) if (directory / 'mission_profile.json').exists() else {}
    if profile and not profile.get('paper_protocol', False):
        from uav_search.mission import mission_report
        mission = mission_report(directory, frames, status)
    # Keep two seconds before the first map; omit most model-loading time from the video.
    first_ready = next((i for i, frame in enumerate(frames)
                        if frame["runtime"].get("planning_cycles", 0)), 0)
    video_frames = frames if profile.get('video_include_warmup', False) else frames[max(0, first_ready - 4):]
    expansion_max = max(float(maps["exploration"].max()), 1)
    playback_speed = profile.get('video_playback_speed', 2)
    playback_fps = 2 * playback_speed
    # Hold the latest captured frame on a real-time 2 Hz presentation grid.
    # RPC stalls must remain visible as elapsed time rather than accelerating video.
    if profile.get('video_include_warmup', False):
        from bisect import bisect_right
        timestamps = [frame['elapsed_s'] for frame in video_frames]
        video_frames = [video_frames[max(0, bisect_right(timestamps, tick)-1)]
                        for tick in np.arange(timestamps[0], timestamps[-1]+.5, .5)]
    writer = imageio_ffmpeg.write_frames(str(directory / "demo.mp4"), (1440, 900), fps=playback_fps,
                                         codec="libx264", quality=7, pix_fmt_out="yuv420p",
                                         macro_block_size=2, ffmpeg_log_level="error")
    writer.send(None)
    final = None
    try:
        for frame in video_frames:
            canvas = Image.new("RGB", (1440, 900), "#0c1422")
            draw = ImageDraw.Draw(canvas)
            text = lambda xy, value, size=18, fill="#dbe6f5", bold=False: draw.text(
                xy, value, font=_font(size, bold), fill=fill)
            info = frame["runtime"]
            text((28, 22), "APEX", 37, bold=True)
            text((158, 34), "AERIAL SEARCH / REAL SIMULATION DEMO", 21, "#72d5e5")
            text((1090, 25), f"REC {frame['elapsed_s']:06.1f}s  |  {playback_speed:g}x playback", 19)
            text((1090, 54), f"{task['map']} / find {task['object_name']}", 17, "#96a8bf")
            draw.line((28, 88, 1410, 88), fill="#2b3d54", width=2)
            text((28, 107), "ONBOARD RGB CAMERA", 19, bold=True)
            image = Image.open(recording / f"{frame['index']:05d}.jpg").convert("RGB")
            canvas.paste(image.resize((520, 520)), (28, 144))
            path = [item["grid"] for item in frames if item["index"] <= frame["index"]]
            with np.load(recording / f"{frame['index']:05d}.npz") as snapshot:
                for i, name in enumerate(MAP_NAMES):
                    x = 586 + i * 280
                    text((x, 107), name.upper(), 19, bold=True)
                    values = snapshot[name]
                    if name == "attraction":
                        values = values[..., 0]
                    scale = expansion_max if name == "exploration" else 1
                    projection = values.max(axis=2).T[::-1]
                    pixels = (colormaps["viridis"](np.clip(projection / scale, 0, 1))[..., :3] * 255).astype("uint8")
                    panel = Image.fromarray(pixels).resize((240, 240), Image.Resampling.NEAREST)
                    overlay = ImageDraw.Draw(panel)
                    coordinates = [(float(p[0] * 6 + 3), float(237 - p[1] * 6)) for p in path]
                    if len(coordinates) > 1:
                        overlay.line(coordinates, fill="#58e8f5", width=2)
                    px, py = coordinates[-1]
                    overlay.ellipse((px-4, py-4, px+4, py+4), fill="white", outline="black", width=1)
                    canvas.paste(panel, (x, 144))
                    text((x, 398), f"{np.count_nonzero(values):,} populated voxels", 16, "#96a8bf")
            text((586, 437), "Height projection | 5 m voxels | cyan: measured flight path", 17, "#96a8bf")
            if mission is not None:
                message = (f"INJECTED SEMANTIC DELAY: {info.get('semantic_delay_remaining_s', 0):.0f}s remaining"
                           if info.get('semantic_delay_active') else 'Semantic inference runs independently of flight control')
                text((586, 459), message, 17, '#ffca71' if info.get('semantic_delay_active') else '#72d5e5')
            cards = [
                ("01  SEMANTIC MEMORY", f"Qwen + Grounding DINO + SAM  /  {info.get('planning_cycles', 0)} updates"),
                ("02  ACTION POLICY", f"Pretrained PPO  /  {info.get('completed_actions', 0)} actions completed"),
                ("03  TARGET GROUNDING", f"Grounding DINO  /  {info.get('detection_cycles', 0)} detector cycles"),
            ]
            if mission is not None:
                cards = [
                    ('01  PERSISTENT SEMANTIC MEMORY', f"v{info.get('map_version', 0)} / age {info.get('semantic_map_age_s', 0):.1f}s / {info.get('historic_voxels_outside_view', 0)} historic voxels outside view"),
                    ('02  CONTROL / PPO + VISUAL INSPECTION', f"{info.get('completed_actions', 0)} control actions / {info.get('obstacle_updates', 0)} obstacle updates / {info.get('safety_interventions', 0)} filtered"),
                    ('03  TARGET APPEARANCE VERIFICATION', f"{info.get('detection_cycles', 0)} scans / {info.get('candidate_inspections', 0)} checks / {info.get('candidate_confirmations', 0)} views / {info.get('verification_pending', 0)} pending")]
            for i, (title, detail) in enumerate(cards):
                y = 486 + i * 89
                draw.rounded_rectangle((580, y, 1410, y + 76), radius=10, fill="#172539")
                text((600, y + 9), title, 18, "#72d5e5", True)
                text((600, y + 39), detail, 18)
            phase = info.get("phase", "loading perception models")
            action = info.get("action_id")
            action_text = ACTION_NAMES[action] if action is not None else "WAIT FOR FIRST MAP"
            text((28, 688), action_text, 27, "#72d5e5", True)
            text((28, 730), phase.upper(), 17)
            x, y, z = frame["position"]
            text((28, 762), f"NED: X {x:7.1f}   Y {y:7.1f}   Z {z:6.1f} m", 17, "#96a8bf")
            text((28, 792), f"Heading: {frame['yaw_deg']:6.1f} deg  |  real AirSim telemetry", 16, "#96a8bf")
            if mission is not None:
                text((28, 824), f"Selection: {info.get('last_selection_reason', 'initializing')}", 15, '#ffca71')
            semantics = info.get("latest_semantics", {})
            labels = semantics.get("labels", [])
            scores = semantics.get("attraction_scores", [])
            text((586, 778), "QWEN SCENE RELEVANCE", 17, "#72d5e5", True)
            pairs = [f"{label} {score:.1f}" for label, score in zip(labels, scores)]
            text((586, 810), "  |  ".join(pairs)[:85] or "Waiting for semantic inference...", 16)
            text((28, 862), f"Asynchronous inference / {config['map_mode']} map / existing weights / maps retain the last semantic update during flight", 16, "#96a8bf")
            writer.send(np.asarray(canvas))
            final = canvas
    finally:
        writer.close()
    final.save(directory / "demo.png")
    checks_html = "".join(f"<li>{'✓' if passed else '✗'} {name}</li>"
                          for name, passed in evidence['checks'].items())
    (directory / "demo.html").write_text(f'''<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><title>APEX 仿真 Demo</title>
<style>body{{background:#0c1422;color:#dbe6f5;font:17px system-ui;max-width:1200px;margin:40px auto;padding:0 24px}}
video{{width:100%;border-radius:12px}}a{{color:#72d5e5}}li{{margin:8px 0}}p{{line-height:1.7}}</style>
<h1>APEX 仿真 Demo</h1>
<p>真实 {task['map']} / AirSim 画面、三维地图投影、PPO 动作与独立目标检测。视频为 {playback_speed:g} 倍速，画面内保留实际采集时间。
直接使用现有模型权重和 Qwen API；演示以技术链路运行作为验收。</p>
<video controls poster="demo.png" src="demo.mp4"></video>
<p>已执行 {evidence['control_actions']} 个主循环动作（其中 {evidence['ppo_actions']} 个由 PPO 选择），更新 {evidence['semantic_updates']} 轮语义地图，
完成 {evidence['detector_cycles']} 轮目标检测。遥测记录的最大位移 {evidence['max_displacement_m']:.1f} 米。</p>
<ul>{checks_html}</ul>
<p><a href="demo.mp4">下载视频</a> · <a href="demo_summary.json">链路验证数据</a> ·
<a href="recording/timeline.jsonl">逐帧时间与遥测</a></p></html>''', encoding='utf-8')
    if mission is not None:
        from uav_search.mission import write_mission_html
        write_mission_html(directory, mission)
    print(json.dumps(evidence, indent=2), flush=True)
    if not evidence["pipeline_operational"]:
        raise RuntimeError("Demo evidence is incomplete; inspect demo_summary.json")
    print("Demo video:", directory / "demo.mp4", flush=True)
    return evidence


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    render_demo(parser.parse_args().directory)
