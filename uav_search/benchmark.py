"""Run a fixed official diagnostic subset and retain every episode outcome."""
import argparse
import hashlib
from html import escape
import json
from pathlib import Path
import subprocess
import sys
import shutil

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TASK_IDS = [15, 65, 62]
PAPER = {'sr_percent': 13.33, 'ne_m': 54.59, 'osr_percent': 20.0,
         'spl_percent': 10.14, 'step_latency_s': .97, 'safe_distance_m': 345.51}
LIMITATIONS = [
    '固定的 3 个官方任务只是诊断子集，不能代表论文 120 个测试任务。',
    '发布权重实际使用三个 Flatten 分支的 CombinedExtractor，与论文描述的三个 CNN 分支不同。',
    '使用已配置的 Qwen 3.8 Flash API，替代论文引用的 Qwen2.5-VL。',
    '保留 RGB 解码、几何投影及 API 兼容修正。最终接近检测所得坐标，以真实机体终点验收；作者脚本按检测坐标计算成功后飞到 -30 米高度，两者口径有差异。',
    '本机硬件与阻塞动作执行不同；动作间隔包含飞行执行时间，不能拿纯策略计算时间冒充论文 Step Latency。',
]


def make_profile(task):
    return {'name': 'Released PPO / original official task', 'paper_protocol': True,
        'task_id': task['task_id'], 'title_zh': f"官方任务 {task['task_id']}：{task['map']} / {task['object_name']}",
        'description': task['description'], 'max_steps': 200, 'performance_metrics': True,
        'success_distance_m': 10, 'controller': 'released_ppo_without_demo_control_extensions',
        'camera_pitch_degrees': 0, 'camera_fov_degrees': 90,
        'detector_box_threshold': .3, 'detector_text_threshold': .7,
        'detector_max_candidates': 1, 'detector_device': 'cuda:0',
        'video_include_warmup': True, 'video_playback_speed': 1}


def summarize(directory):
    import numpy as np
    directory = Path(directory)
    protocol = json.loads((directory / 'protocol.json').read_text())
    rows = []
    intervals = []
    for tid in protocol['task_ids']:
        case = directory / f'task_{tid}'
        if not (case / 'performance.json').exists():
            process_record = directory / f'task_{tid}_process.json'
            rows.append({'task_id': tid, 'state': 'infrastructure_failure' if process_record.exists() else 'pending',
                         'process': json.loads(process_record.read_text()) if process_record.exists() else None})
            continue
        metrics = json.loads((case / 'performance.json').read_text())
        task = json.loads((case / 'task.json').read_text())
        events = [json.loads(line) for line in (case / 'mission_events.jsonl').read_text().splitlines()]
        selected = [event['time'] for event in events if event['kind'] == 'action_selected']
        intervals.extend(np.diff(selected).tolist())
        rows.append({'task_id': tid, 'map': task['map'], 'target': task['object_name'],
                     'state': 'finished', **metrics})
    finished = [row for row in rows if row['state'] == 'finished']
    operational = [row for row in finished if not row.get('operational_error')]
    n = len(operational)
    avg = lambda key: float(np.mean([row[key] for row in operational])) if n else None
    aggregate = {'episodes_planned': len(rows), 'episodes_finished': len(finished),
        'operational_errors': len(finished)-n + sum(r['state']=='infrastructure_failure' for r in rows), 'episodes_evaluated': n,
        'sr_percent': 100*avg('task_complete') if n else None,
        'endpoint_within_threshold_percent': 100*avg('navigation_success') if n else None,
        'ne_m': avg('navigation_error_m'), 'osr_percent': 100*avg('oracle_success') if n else None,
        'spl_percent': 100*avg('spl_reference') if n else None,
        'mean_action_interval_s': float(np.mean(intervals)) if intervals else None,
        'p95_action_interval_s': float(np.quantile(intervals, .95)) if intervals else None,
        'action_intervals_measured': len(intervals),
        'mean_collision_free_distance_m': avg('collision_free_distance_m'),
        'full_benchmark_reproduced': False}
    result = {'protocol': protocol, 'aggregate': aggregate, 'episodes': rows,
              'paper_reference': PAPER, 'limitations': LIMITATIONS}
    engineering_metrics = directory/'task_26_released/performance.json'
    if engineering_metrics.exists():
        result['paper_goal_inference_demo'] = json.loads(engineering_metrics.read_text())
    diagnostic_metrics = directory/'task_65_engineering/performance.json'
    if diagnostic_metrics.exists():
        result['engineering_diagnostic_incomplete'] = json.loads(diagnostic_metrics.read_text())
    development_file = directory/'engineering_development.json'
    development = json.loads(development_file.read_text()) if development_file.exists() else None
    if development:
        result['engineering_development'] = development
        for trial in result['engineering_development']['engineering_trials']:
            metrics_file = directory/trial['directory']/'performance.json'
            if metrics_file.exists():
                trial['metrics'] = json.loads(metrics_file.read_text())
    (directory / 'summary.json').write_text(json.dumps(result, ensure_ascii=False, indent=2))
    fmt = lambda val: '—' if val is None else f'{val:.2f}'
    table_rows = ''.join(f'''<tr><td>{r['task_id']}</td><td>{escape(r.get('map',''))} / {escape(r.get('target',''))}</td>
<td>{'完成' if r.get('task_complete') else escape(r.get('termination_reason',r['state']))}</td>
<td>{fmt(r.get('flight_elapsed_s'))}</td><td>{fmt(r.get('actual_path_length_m'))}</td>
<td>{fmt(r.get('navigation_error_m'))}</td><td>{r.get('control_steps','—')}</td>
<td><a href="task_{r['task_id']}/performance.html">报告与原速视频</a></td></tr>''' for r in rows)
    comparisons = [('SR (%)','sr_percent','sr_percent'), ('NE (m)','ne_m','ne_m'),
        ('OSR (%)','osr_percent','osr_percent'), ('SPL (%)','spl_percent','spl_percent'),
        ('动作间隔 (s)','mean_action_interval_s','step_latency_s'),
        ('平均首次碰撞前距离 (m)','mean_collision_free_distance_m','safe_distance_m')]
    compare_rows = ''.join(f'<tr><td>{label}</td><td>{fmt(aggregate[ours])}</td><td>{fmt(PAPER[theirs])}</td></tr>'
                           for label,ours,theirs in comparisons)
    limits = ''.join(f'<li>{escape(note)}</li>' for note in LIMITATIONS)
    paper_demo = result.get('paper_goal_inference_demo', {})
    paper_demo_outcome = ('任务完成' if paper_demo.get('task_complete') else
        f"{paper_demo.get('control_steps','—')} 个动作后以 {paper_demo.get('termination_reason','unknown')} 终止，任务未完成")
    provenance_links = ' · '.join(f'<a href="{name}">{label}</a>' for name,label in [
        ('checkpoint_upstream_match.json','与上游权重校验'),('model_weights_sha256.json','四份模型指纹'),
        ('hardware.json','本机执行配置'),('video_validation.json','视频解码检查'),
        ('final_reporting_sha256.json','最终报告代码指纹')]
        if (directory/name).exists())
    difficulty_note = ''
    difficulty_file = directory/'task_difficulty_audit.json'
    if difficulty_file.exists():
        difficulty = json.loads(difficulty_file.read_text())
        difficulty_note = f'''<p>任务尺度核对：本仓库 {difficulty['episodes']} 个测试任务的参考路径中位数为 {difficulty['median_m']:g} m，最长 {difficulty['max_m']:g} m；原冲浪板任务为 82 m，按参考路径排第 {difficulty['surfboard_rank_descending']}。时长短本身不表示任务偏简单，参考路径也不是完整难度指标。此前冲浪板为多次调试后的工程案例，不进入本次固定任务统计。<a href="task_difficulty_audit.json">任务尺度数据</a></p>'''
    engineering_link = (f'<h2>论文原图目标外观：发布版本完整推理</h2><p><a href="task_26_released/performance.html">作者原始红白阳伞任务 26：完整报告与原速视频</a>。{escape(paper_demo_outcome)}。目标外观与论文图 4 相符，未确认该图任务编号或起点相同。本例来自作者训练任务文件，只执行推理；不计入上表的测试集统计。使用原始起点、描述、相机和检测阈值，直接执行发布 PPO 与 source 建图，无增强控制。source 探索图近似视锥与论文 ray casting 描述存在差异。</p>'
                        if engineering_metrics.exists() else '')
    if diagnostic_metrics.exists():
        engineering_link += '<p><a href="task_65_engineering/performance.html">此前同步复核诊断（中止，非完整任务）</a> · <a href="engineering_development.json">工程开发记录</a></p>'
    if (directory/'task_65_async/performance.json').exists():
        engineering_link += '<p><a href="task_65_async/performance.html">此前异步版本（错误目标接近失败）</a>。后续修正空间关联与属性核对；此记录保留，不作为成功演示。</p>'
    for name, label in [('task_65_consistent','黑伞空间关联诊断（中止，未完成）'),
                        ('task_26_paper_goal','城市高度限制诊断（中止，未完成）'),
                        ('task_26_rooftop','工程扫描开销诊断（中止，未完成）')]:
        if (directory/name/'performance.json').exists():
            engineering_link += f'<p><a href="{name}/performance.html">{label}</a></p>'
    (directory / 'index.html').write_text(f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<title>APEX 官方任务复跑与论文差距</title><style>body{{max-width:1200px;margin:40px auto;padding:0 24px;background:#0c1422;color:#dbe6f5;font:17px system-ui}}td,th{{padding:10px;text-align:left;border-bottom:1px solid #345}}a{{color:#72d5e5}}p,li{{line-height:1.7}}</style>
<h1>APEX 官方任务复跑</h1><p>已评估 {n} / {len(rows)} 个预先选定的发布策略任务，每个只跑一次，全部结果均保留。原始目标描述与出生位置不变，动作预算 200；未启用演示动作过滤、主动扫描、颜色候选或 Qwen 外观复核。保留三个异步模块与发布的 PPO 权重，不训练。工程开发记录另列，不计入该统计。</p>
{difficulty_note}
<table><tr><th>编号</th><th>场景 / 目标</th><th>结果</th><th>时长 s</th><th>路径 m</th><th>NE m</th><th>动作</th><th>证据</th></tr>{table_rows}</table>
<h2>与论文的数值对照</h2><p>左列为本次小样本实测，右列为论文整套测试的参考值。样本与实现存在差异，因此表格不能证明达到、超过或统计复现论文性能。Safe Dist. 的碰撞前距离统计也未确认与作者评测程序完全相同。</p>
<table><tr><th>指标</th><th>本次诊断子集</th><th>论文 Overall / Table 2</th></tr>{compare_rows}</table>
{engineering_link}<h2>复现差异与证据口径</h2><ul>{limits}</ul><p>成功需实际终点距标注目标小于 10 m、已检测目标且全程无碰撞。SR 使用该较严格口径，同时在 JSON 中保留仅按终点距离的比例。SPL 使用官方 geodesic_distance 和 10 Hz 真实机体轨迹；OSR 使用轨迹最小距离。三维地图和控制阶段不使用目标标注规划。视频为 1 倍速，保留模型加载等待和真实 RPC 停顿。</p>
<p><a href="summary.json">全部指标</a> · <a href="protocol.json">预定任务与协议</a> · <a href="checkpoint_architecture.txt">发布权重的实际网络</a> · <a href="checkpoint_audit.json">权重训练元数据</a> · <a href="https://arxiv.org/html/2602.00551v1#S4">论文实验原文</a></p><p>{provenance_links}</p></html>''', encoding='utf-8')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--summarize-only', action='store_true')
    args = parser.parse_args()
    directory = args.output.resolve()
    if args.summarize_only:
        print(json.dumps(summarize(directory)['aggregate'], indent=2))
        return
    if directory.exists():
        parser.error('Choose a new output directory; completed runs are never overwritten or retried.')
    directory.mkdir(parents=True)
    tasks = json.loads((ROOT / 'uav_search/task_map/val_tasks.json').read_text())
    protocol = {'task_ids': DEFAULT_TASK_IDS, 'max_steps': 200, 'training': False,
        'selection_rule': 'Before runs: CabinLake longest reference path; Venice Umbrella category as Figure 4 (exact episode unknown); Venice longest non-church reference path.',
        'paper_url': 'https://arxiv.org/html/2602.00551v1', 'paper_overall': PAPER, 'limitations': LIMITATIONS}
    (directory / 'protocol.json').write_text(json.dumps(protocol, ensure_ascii=False, indent=2))
    files = (list((ROOT/'uav_search').glob('*.py'))
             + [ROOT/'configs/paper_settings.json', ROOT/'uav_search/task_map/val_tasks.json',
                ROOT/'pyproject.toml', ROOT/'uv.lock', ROOT/'scripts/launch_cabinlake.sh', ROOT/'scripts/launch_venice.sh'])
    source = {}
    for path in files:
        relative = path.relative_to(ROOT)
        source[str(relative)] = hashlib.sha256(path.read_bytes()).hexdigest()
        snapshot = directory/'source_snapshot'/relative
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, snapshot)
    for path in (ROOT/'models').glob('*'):
        if path.is_file():
            source[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    (directory / 'source_sha256.json').write_text(json.dumps(source, indent=2))
    from stable_baselines3 import PPO
    from uav_search.config import ACTION_MODEL_PATH
    model = PPO.load(ACTION_MODEL_PATH, device='cpu')
    (directory / 'checkpoint_architecture.txt').write_text(str(model.policy))
    (directory / 'checkpoint_audit.json').write_text(json.dumps({
        'num_timesteps': model.num_timesteps, 'n_updates': model._n_updates,
        'policy_kwargs': model.policy_kwargs,
        'feature_extractor': str(model.policy.features_extractor)}, indent=2))
    del model
    for tid in DEFAULT_TASK_IDS:
        task = next(t for t in tasks if t['task_id'] == tid)
        scene = task['map']
        project = {'CabinLake': 'CabinLake', 'Venice': 'Vinice_test1'}[scene]
        executable = ROOT / f'environments/{scene}/{project}/Binaries/Linux/{project}-Linux-Shipping'
        if not executable.exists():
            subprocess.run([sys.executable, str(ROOT/'scripts/download_environment.py'), '--scene', scene], check=True)
        profile = directory / f'profile_{tid}.json'
        profile.write_text(json.dumps(make_profile(task), ensure_ascii=False, indent=2))
        with (directory / f'task_{tid}.log').open('w') as log:
            completed = subprocess.run([sys.executable, '-u', '-m', 'uav_search.cli', 'mission',
                '--mission-profile', str(profile), '--launch', scene.lower(), '--map-mode', 'raycast',
                '--simulator-settings', str(ROOT/'configs/paper_settings.json'),
                '--output', str(directory/f'task_{tid}')], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        (directory / f'task_{tid}_process.json').write_text(json.dumps({'returncode':completed.returncode}))
        summarize(directory)
    print(directory / 'index.html')


if __name__ == '__main__':
    main()
