"""Reproducible, inference-only entry points for APEX."""
import argparse
import base64
from dataclasses import asdict
import json
import os
from pathlib import Path
import signal
import subprocess
import time

from uav_search import config


def validate_mission_profile(profile):
    if profile and profile.get('paper_protocol'):
        extensions = ['active_scan_distance_m', 'semantic_waypoint_control', 'semantic_memory_scan_heading',
                      'detector_color_hint', 'semantic_delay_seconds', 'separate_collision_camera',
                      'async_verification', 'initial_scan', 'detector_prompt_labels', 'semantic_context_fallback_score',
                      'vlm_localization', 'initial_climb_m', 'coverage_search',
                      'vlm_multiscale', 'inspection_recheck', 'track_visual_candidates',
                      'require_depth_walls', 'candidate_observation_standoff_m',
                      'confirmation_reference_view', 'verification_sensor_context',
                      'approach_depth_guard', 'inspect_structural_reference_view', 'scan_finish_unconfirmed']
        enabled = [name for name in extensions if profile.get(name)]
        if enabled:
            raise ValueError('paper_protocol cannot enable demo extensions: ' + ', '.join(enabled))


def wait_for_simulator(process=None, timeout=180):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process is not None and process.poll() is not None:
            raise RuntimeError("Simulator exited; inspect simulator.log")
        try:
            client = config.airsim_client(timeout_value=2)
            if client.ping():
                time.sleep(1)
                if process is not None and process.poll() is not None:
                    raise RuntimeError('Simulator exited during readiness check')
                if not client.ping():
                    continue
                return client
        except Exception:
            pass
        time.sleep(2)
    raise TimeoutError("AirSim RPC did not become ready")


def stop_simulator(process):
    if process is not None and process.poll() is None:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
    if process is not None:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def doctor():
    import torch
    import numpy as np
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import VecNormalize
    from uav_search.multiprocess_s import MockVecEnv, OBSERVATION_SPACE, ACTION_SPACE
    torch.set_num_threads(2)
    policy = PPO.load(config.ACTION_MODEL_PATH, device=config.DEVICE)
    stats = VecNormalize.load(config.STATS_PATH, MockVecEnv(OBSERVATION_SPACE, ACTION_SPACE))
    stats.training = False
    obs = {name: np.zeros(space.shape, np.float32) for name, space in OBSERVATION_SPACE.spaces.items()}
    action, _ = policy.predict(stats.normalize_obs(obs), deterministic=True)
    result = {"python_environment": "uv", "torch": torch.__version__, "device": config.DEVICE,
              "cuda_available": torch.cuda.is_available(), "ppo_action": int(action),
              "qwen_model": os.getenv("QWEN_MODEL"),
              "qwen_key_configured": bool(os.getenv("DASHSCOPE_API_KEY")),
              "dino_downloaded": (Path(config.DINO_MODEL_DIR) / "model.safetensors").exists(),
              "sam_downloaded": (Path(config.SAM_MODEL_DIR) / "model.safetensors").exists()}
    print(json.dumps(result, indent=2))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["doctor", "qwen-check", "simulator-check", "run", "demo", "mission",
                                            "fleet", "fleet-check", "fleet-dag"])
    parser.add_argument('--mission-profile', type=Path, default=config.ROOT / 'configs/complex_search.json')
    parser.add_argument('--fleet-profile', type=Path)
    parser.add_argument('--fleet-size', type=int, choices=range(2, 6), help='Select the first N aircraft from the fleet profile')
    parser.add_argument('--instruction', help='Natural-language mission for fleet-dag')
    parser.add_argument('--fleet-command-inbox', type=Path, help='Optional append-only local fleet command JSONL')
    parser.add_argument('--fleet-degraded-exercise', action='store_true', help='Inject simulation-only fleet link faults')
    parser.add_argument("--image", type=Path, default=config.ROOT / "main.png")
    parser.add_argument("--device", default=config.DEVICE)
    parser.add_argument('--detector-device', help='Override the mission or fleet target detector device independently')
    parser.add_argument("--launch", choices=["blocks", "cabinlake", "venice"])
    parser.add_argument('--simulator-settings', type=Path, default=config.ROOT / 'settings.json')
    parser.add_argument("--task-id", type=int)
    parser.add_argument("--tasks", type=Path, default=config.ROOT / "uav_search/task_map/val_tasks.json")
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--map-mode", choices=["source", "raycast"])
    parser.add_argument("--output", type=Path)
    parser.add_argument('--trace', action='store_true', help='Archive RPC/HTTP payloads and intermediate model tensors')
    args = parser.parse_args()
    is_fleet = args.command in {'fleet', 'fleet-check', 'fleet-dag'}
    if (args.command == 'fleet-dag') != (args.instruction is not None):
        parser.error('fleet-dag requires --instruction, which is only used by fleet-dag')
    if (args.fleet_size is not None or args.fleet_profile is not None) and not is_fleet:
        parser.error('--fleet-size and --fleet-profile require a fleet command')
    if args.fleet_command_inbox and (args.command != 'fleet' or not args.fleet_command_inbox.is_file()):
        parser.error('--fleet-command-inbox requires fleet mode and an existing local file')
    if args.fleet_degraded_exercise and args.command != 'fleet':
        parser.error('--fleet-degraded-exercise requires fleet mode')
    mission_profile = json.loads(args.mission_profile.read_text()) if args.command == 'mission' else None
    validate_mission_profile(mission_profile)
    if args.detector_device and args.command not in {'fleet', 'fleet-dag'}:
        if mission_profile is None:
            parser.error('--detector-device requires mission mode')
        mission_profile['detector_device'] = args.detector_device
    is_demo = args.command in {'demo', 'mission'}
    if args.task_id is None:
        args.task_id = mission_profile['task_id'] if mission_profile else (11 if is_demo else 10)
    if args.max_steps is None:
        args.max_steps = mission_profile['max_steps'] if mission_profile else (12 if is_demo else 20)
    if args.map_mode is None:
        args.map_mode = 'raycast' if is_demo else 'source'
    if is_demo and args.launch is None:
        args.launch = 'cabinlake'
    if is_fleet and args.launch is None:
        args.launch = 'cabinlake'
    if args.max_steps < 1:
        parser.error("--max-steps must be positive")
    config.DEVICE = args.device
    os.environ["APEX_DEVICE"] = args.device
    output = args.output or config.ROOT / "outputs" / time.strftime("%Y%m%d-%H%M%S")
    if is_demo and (output / "recording/timeline.jsonl").exists():
        parser.error("Demo recording already exists; choose a new --output directory")
    output.mkdir(parents=True, exist_ok=True)
    if args.trace:
        os.environ['APEX_TRACE_DIR'] = str((output / 'trace').resolve())
        from uav_search.trace import capture_provenance
        capture_provenance(output)
    if args.command in {"run", "demo", "mission"}:
        (output / "run_config.json").write_text(json.dumps({
            "mode": args.command, "device": args.device, "map_mode": args.map_mode, "max_steps": args.max_steps,
            "task_id": args.task_id, "tasks": str(args.tasks), "launch": args.launch,
            "qwen_model": os.getenv("QWEN_MODEL"), "qwen_base_url": os.getenv("QWEN_BASE_URL"),
            "airsim_host": os.getenv("AIRSIM_HOST", "127.0.0.1"),
            "airsim_port": int(os.getenv("AIRSIM_PORT", "41460")),
        }, indent=2))
    if mission_profile is not None:
        (output / 'mission_profile.json').write_text(json.dumps(mission_profile, ensure_ascii=False, indent=2))
    if args.command == "doctor":
        (output / "doctor.json").write_text(json.dumps(doctor(), indent=2))
        return
    if args.command == "qwen-check":
        from uav_search.api_test import generate_object_description
        result = generate_object_description(base64.b64encode(args.image.read_bytes()).decode(),
                                             "Find a boat in this scene.")
        (output / "qwen_check.json").write_text(json.dumps(result, indent=2))
        print(json.dumps(result, ensure_ascii=False, indent=2))
        if not result["success"]:
            raise RuntimeError("Qwen image check failed")
        return
    launch_settings = args.simulator_settings
    if is_fleet:
        import socket
        from uav_search.fleet_airsim import configure_scene
        from uav_search.fleet_search import load_profile

        size = args.fleet_size
        if args.command == 'fleet-check' and args.fleet_profile is None and size is None:
            size = 5
        profile = args.fleet_profile or config.ROOT / 'configs/fleet_cabinlake_hut.json'
        try:
            task, search_options = load_profile(profile, size)
        except (OSError, ValueError) as error:
            parser.error(str(error))
        if args.fleet_degraded_exercise and len(task.aircraft) != 2:
            parser.error('The degraded fleet exercise requires exactly two aircraft')
        if any((output / name).exists() for name in ('fleet_events.jsonl', 'fleet_platform.json')):
            parser.error('Fleet recording already exists; choose a new --output directory')
        if args.launch == 'blocks':
            parser.error('Use a matching CabinLake or Venice scene for the fleet profile')
        host, port = os.getenv('AIRSIM_HOST', '127.0.0.1'), int(os.getenv('AIRSIM_PORT', '41460'))
        if host not in {'127.0.0.1', 'localhost'}:
            parser.error('Fleet mode launches a local AirSim instance; set AIRSIM_HOST=127.0.0.1')
        with socket.socket() as connection:
            connection.settimeout(.5)
            if connection.connect_ex((host, port)) == 0:
                parser.error('AirSim port is in use; set AIRSIM_PORT to an unused port')
        launch_settings = output / 'simulator_settings.json'
        settings = configure_scene(json.loads(args.simulator_settings.read_text()), task, port)
        launch_settings.write_text(json.dumps(settings, indent=2) + '\n')
        (output / 'fleet_profile.json').write_text(json.dumps(dict(assignment=asdict(task), search=asdict(search_options)),
                                                               ensure_ascii=False, indent=2) + '\n')
        if args.command == 'fleet-dag':
            from uav_search.global_planner import create_plan, dispatch_ready

            plan = create_plan(output, args.instruction, task)
            first_dispatch = dispatch_ready(output)
            print(json.dumps({'mission_id': plan['mission_id'], 'planner_model': plan['model'],
                              'newly_dispatched': first_dispatch['newly_dispatched']}, ensure_ascii=False), flush=True)
    process = None
    log_handle = None
    try:
        if args.launch:
            if not is_fleet:
                (output / 'simulator_settings.json').write_text(launch_settings.read_text())
            log_handle = (output / "simulator.log").open("w")
            for attempt in range(1, 4):
                process = subprocess.Popen(["bash", str(config.ROOT / "scripts" / f"launch_{args.launch}.sh")],
                                           stdout=log_handle, stderr=subprocess.STDOUT, start_new_session=True,
                                           env=dict(os.environ, APEX_SIMULATOR_SETTINGS=str(launch_settings.resolve())))
                try:
                    client = wait_for_simulator(process, timeout=60)
                    break
                except Exception as error:
                    stop_simulator(process)
                    if attempt == 3:
                        raise
                    print(f'Simulator startup attempt {attempt} failed ({type(error).__name__}); restarting.', flush=True)
        else:
            client = wait_for_simulator()
        client.simRunConsoleCommand("t.MaxFPS 20")
        if args.command == 'fleet-dag':
            from uav_search.dag_flight import run_dag

            result = run_dag(task, search_options, output, plan, detector_device=args.detector_device or args.device)
            print(json.dumps({'status': result['status'], 'node_states': result['node_states'], 'output': str(output)}))
            if result['status'] != 'completed':
                raise SystemExit(1)
            return
        if args.command == 'fleet-check':
            from uav_search.fleet_airsim import check_fleet_platform

            result = check_fleet_platform(task, search_options.camera_pitch_deg)
            (output / 'fleet_platform.json').write_text(json.dumps(result, indent=2) + '\n')
            print(json.dumps({'ready': result['ready'], 'fleet_size': result['fleet_size'], 'output': str(output)}))
            if not result['ready']:
                raise SystemExit(1)
            return
        if args.command == 'fleet':
            from uav_search.fleet_search import run_fleet
            from uav_search.fleet_exercises import exercise_degraded

            result = run_fleet(task, search_options, output, args.detector_device or args.device, args.device,
                               inbox=args.fleet_command_inbox, exercise=exercise_degraded if args.fleet_degraded_exercise else None)
            print(json.dumps({'status': result['status'], 'reason': result['reason'], 'output': str(output)}))
            if args.fleet_degraded_exercise:
                from uav_search.fleet_validation import verify_degraded

                exercise_result = verify_degraded(output)
                (output / 'fleet_degradation.json').write_text(json.dumps(exercise_result, indent=2) + '\n')
                if not exercise_result['passed']:
                    raise SystemExit(1)
            elif result['status'] != 'completed':
                raise SystemExit(1)
            return
        if args.command == "simulator-check":
            from uav_search.airsim_utils import get_images
            import numpy as np
            image, depth, *_ = get_images(client)
            image.save(output / "rgb.png")
            np.save(output / "depth.npy", depth)
            print(json.dumps({"connected": True, "rgb_size": image.size, "depth_shape": depth.shape,
                              "finite_depth_pixels": int(np.isfinite(depth).sum()), "output": str(output)}))
            return
        import airsim
        import multiprocessing
        from uav_search.multiprocess_s import UAVSearchAgent
        multiprocessing.set_start_method("spawn", force=True)
        tasks = json.loads(args.tasks.read_text())
        task = next((task for task in tasks if task["task_id"] == args.task_id), None)
        if task is None:
            raise ValueError(f"Task {args.task_id} not found")
        if mission_profile is not None:
            if task['task_id'] != mission_profile['task_id']:
                raise ValueError('Mission profile must match task-id')
            task = dict(task, description=mission_profile['description'])
        if args.launch == "cabinlake" and task["map"] != "CabinLake":
            raise ValueError("Choose a CabinLake task for --launch cabinlake")
        if args.launch == "venice" and task["map"] != "Venice":
            raise ValueError("Choose a Venice task for --launch venice")
        if args.launch == "blocks":
            raise ValueError("Blocks is for simulator-check; use a matching task scene for navigation")
        for folder in [config.DINO_MODEL_DIR, config.SAM_MODEL_DIR]:
            if not (Path(folder) / "model.safetensors").exists():
                raise FileNotFoundError("Run: uv run python scripts/download_models.py")
        (output / "task.json").write_text(json.dumps(task, indent=2))
        agent = UAVSearchAgent(airsim.Vector3r(*task["start_position"]),
                               airsim.Vector3r(*task["object_position"]), task["object_name"],
                               task["description"], log_dir=str(output), max_steps=args.max_steps,
                               map_mode=args.map_mode, record_demo=is_demo, mission_profile=mission_profile)
        try:
            print("Experiment log:", agent.run())
        except Exception:
            if mission_profile and mission_profile.get('performance_metrics') and (output / 'flight_telemetry.jsonl').exists():
                from uav_search.performance import write_performance_report
                try:
                    write_performance_report(output)
                except Exception as report_error:
                    print('Could not evaluate interrupted run:', report_error)
            raise
        if is_demo:
            if mission_profile and mission_profile.get('performance_metrics'):
                from uav_search.performance import write_performance_report
                write_performance_report(output)
            from uav_search.demo import render_demo
            render_demo(output)
    finally:
        stop_simulator(process)
        if log_handle is not None:
            log_handle.close()


if __name__ == "__main__":
    main()
