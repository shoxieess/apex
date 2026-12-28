"""Build a local, inspectable process/data report for one instrumented episode."""
import argparse
import base64
from collections import Counter
import csv
import hashlib
from html import escape
import json
from pathlib import Path
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def references(value):
    if isinstance(value, dict):
        if 'artifact' in value:
            yield value
        for item in value.values():
            yield from references(item)
    elif isinstance(value, list):
        for item in value:
            yield from references(item)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    directory = args.directory.resolve()
    trace = directory / 'trace'
    inspect = trace / 'inspect'
    inspect.mkdir(exist_ok=True)
    events = []
    for stream in sorted(trace.glob('events_*.jsonl')):
        for line_no, line in enumerate(stream.read_text().splitlines(), 1):
            event = json.loads(line)
            event['stream'] = stream.name
            event['line'] = line_no
            events.append(event)
    events.sort(key=lambda e: e['time'])
    by_id = {event['id']: event for event in events}
    start = events[0]['time']
    counts = Counter(event['kind'] for event in events)
    rpc_counts = Counter(event['method'] for event in events if event['kind'] == 'rpc_request')
    artifact_refs = {ref['artifact']: ref for event in events for ref in references(event)}
    artifact_errors = []
    for relative, ref in artifact_refs.items():
        path = trace / relative
        if not path.exists():
            artifact_errors.append({'artifact': relative, 'error': 'missing'})
            continue
        if 'sha256' in ref:
            valid = hashlib.sha256(path.read_bytes()).hexdigest() == ref['sha256']
        else:
            with np.load(path) as bundle:
                value = bundle['data']
                digest = hashlib.sha256(value.dtype.str.encode() + str(value.shape).encode() + value.tobytes()).hexdigest()
                valid = digest == ref['array_sha256'] and list(value.shape) == ref['shape'] and str(value.dtype) == ref['dtype']
        if not valid:
            artifact_errors.append({'artifact': relative, 'error': 'checksum_or_shape'})
    orphan_responses = [e['id'] for e in events if e['kind'] in {
        'http_response', 'http_error', 'rpc_response', 'rpc_completed', 'rpc_error'}
        and e['request_id'] not in by_id]
    completed_requests = {e['request_id'] for e in events if 'request_id' in e}
    unfinished_requests = [{'id': e['id'], 'kind': e['kind'], 'method': e.get('method')}
                           for e in events if e['kind'] in {'rpc_request', 'http_request'}
                           and e['id'] not in completed_requests]
    responses = {e['request_id']: e for e in events if e['kind'] == 'http_response'}
    rpc_replies = {e['request_id']: e for e in events if e['kind'] in {'rpc_response', 'rpc_completed', 'rpc_error'}}
    motion_methods = {'takeoff', 'land', 'hover', 'rotateToYaw', 'moveToPosition', 'moveToZ', 'moveByVelocity'}
    commands = []
    for event in events:
        if event['kind'] != 'rpc_request' or event['method'] not in motion_methods:
            continue
        reply = rpc_replies.get(event['id'])
        commands.append({'elapsed_s': event['time']-start, 'request': event, 'response': reply})
    dump(inspect / 'flight_commands.json', commands)
    command_rows = ''.join(f'''<tr><td>+{item['elapsed_s']:.1f}s</td>
<td>{escape(item['request']['method'])}</td><td>{escape(json.dumps(item['request']['args']))}</td>
<td>{item['response']['kind'] if item['response'] else '未完成'}</td></tr>''' for item in commands)
    http_cards = []
    for ordinal, event in enumerate(e for e in events if e['kind'] == 'http_request'):
        request_name = f'http_{ordinal:03d}_request.json'
        dump(inspect / request_name, event)
        response = responses.get(event['id'])
        response_name = f'http_{ordinal:03d}_response.json'
        raw = (trace / response['body']['artifact']).read_bytes() if response else b''
        if response:
            try:
                dump(inspect / response_name, json.loads(raw))
            except ValueError:
                (inspect / response_name).write_bytes(raw)
        else:
            dump(inspect / response_name, {'state': 'no_response_recorded', 'request_id': event['id'],
                                         'note': 'Inspect http_error events or worker termination; no provider reply is invented.'})
        body = event['body']
        text = []
        images = []
        for message in body.get('messages', []):
            content = message.get('content', '')
            if isinstance(content, str):
                text.append(f"{message['role']}: {content}")
                continue
            for item in content:
                if item['type'] == 'text':
                    text.append(item['text'])
                elif item['type'] == 'image_url':
                    header, encoded = item['image_url']['url'].split(',', 1)
                    payload = base64.b64decode(encoded)
                    suffix = '.png' if 'png' in header else '.jpg'
                    image_name = f'http_{ordinal:03d}_image_{len(images)}{suffix}'
                    (inspect / image_name).write_bytes(payload)
                    images.append(image_name)
        scene = any('object relevance' in item for item in text)
        localization = any('region proposal' in item for item in text)
        label = '语义对象与相关分数' if scene else ('视觉候选区域提议' if localization else '候选外观复核')
        reply = raw.decode('utf-8', errors='replace')
        if response:
            try:
                reply = json.loads(raw)['choices'][0]['message']['content']
            except (ValueError, KeyError, IndexError, TypeError):
                pass
        pictures = ''.join(f'<a href="trace/inspect/{name}"><img loading="lazy" src="trace/inspect/{name}"></a>' for name in images)
        http_cards.append(f'''<details><summary>#{ordinal} · +{event['time']-start:.1f}s · {label} · HTTP {response['status_code'] if response else '未完成'}</summary>
<p><a href="trace/inspect/{request_name}">完整请求（含实际 base64 图片）</a> · <a href="trace/inspect/{response_name}">原始响应正文</a></p>{pictures}
<pre>{escape(chr(10).join(text))}</pre><pre>{escape(reply)}</pre></details>''')
    policy_rows = []
    for event in (e for e in events if e['kind'] == 'policy_decision'):
        filename = f"policy_step_{event['step']:03d}.json"
        readable = dict(event)
        if event.get('probabilities'):
            with np.load(trace / event['probabilities']['artifact']) as bundle:
                readable['probability_values'] = bundle['data'].tolist()
        dump(inspect / filename, readable)
        policy_rows.append(f'''<tr><td>{event['step']}</td><td>+{event['time']-start:.1f}s</td>
<td>{event['map_version']}</td><td>{event['semantic_map_age_s']:.1f}s</td>
<td>{event['proposed_action']} → {event['selected_action']}</td><td>{escape(event['source'])}</td>
<td><a href="trace/inspect/{filename}">三张地图 / 裁剪 / 归一化输入 / 概率</a></td></tr>''')
    significant = {'camera_observation', 'semantic_dino', 'semantic_segmentation', 'map_commit',
                   'target_dino', 'target_grounding', 'policy_decision', 'vlm_region_proposals', 'vlm_region_grounding'}
    evidence_rows = []
    for ordinal, event in enumerate(e for e in events if e['kind'] in significant):
        filename = f"{ordinal:04d}_{event['kind']}.json"
        dump(inspect / filename, event)
        detail = event.get('labels', event.get('target', event.get('version', '')))
        evidence_rows.append(f'''<tr data-kind="{event['kind']}"><td>+{event['time']-start:.1f}s</td>
<td>{event['process']}</td><td>{event['kind']}</td><td>{escape(str(detail))}</td>
<td><a href="trace/inspect/{filename}">完整中间结果及数组引用</a></td></tr>''')
    with (trace / 'timeline.csv').open('w') as handle:
        writer = csv.writer(handle)
        writer.writerow(['elapsed_s', 'pid', 'process', 'thread', 'kind', 'method', 'id', 'request_id', 'stream', 'line'])
        for event in events:
            writer.writerow([event['time']-start, event['pid'], event['process'], event['thread'], event['kind'],
                             event.get('method', ''), event['id'], event.get('request_id', ''), event['stream'], event['line']])
    task = json.loads((directory / 'task.json').read_text())
    performance = json.loads((directory / 'performance.json').read_text())
    if not (directory / 'mission_summary.json').exists():
        from uav_search.mission import mission_report, write_mission_html
        frames = [json.loads(line) for line in (directory / 'recording/timeline.jsonl').read_text().splitlines()]
        status = json.loads((directory / 'runtime_status.json').read_text())
        mission = mission_report(directory, frames, status)
        write_mission_html(directory, mission)
    else:
        mission = json.loads((directory / 'mission_summary.json').read_text())
    profile = json.loads((directory / 'mission_profile.json').read_text())
    paper_protocol = profile.get('paper_protocol', False)
    historical_appearance = 'appearance_confirmed' in performance.get('acceptance_checks', {})
    if paper_protocol:
        control_note = ('本次直接使用发布 PPO、原始 512×512 / 90° 相机和 DINO 0.3 / 0.7 阈值。'
                        '目标位置来自独立检测与深度投影。')
        grounding_note = '独立 Grounding DINO 持续检测目标，检测后按 RGB-D 估计位置接近。'
    else:
        controls = ['实时深度安全约束']
        controls += ['主动扫视'] if profile.get('active_scan_distance_m') else []
        controls += ['自动分区覆盖'] if profile.get('coverage_search') else []
        controls += ['语义记忆区域引导'] if profile.get('semantic_waypoint_control') else []
        controls += ['视觉语言候选区域提议'] if profile.get('vlm_localization') else []
        controls += ['外观复核' if historical_appearance else '多视角检测与深度定位']
        control_note = '本次配置启用' + '、'.join(controls) + '。'
        grounding_note = ('独立检测与候选外观核对并行运行，确认后按估计位置接近。' if historical_appearance else
                          '不同视角独立检测，利用深度估计位置并确认一致性。')
    reporting_manifest = {}
    root = Path(__file__).resolve().parents[1]
    for relative in ['scripts/render_trace.py', 'scripts/verify_trace.py',
                     'uav_search/demo.py', 'uav_search/mission.py', 'uav_search/performance.py',
                     'uav_search/experiment.py']:
        source = root / relative
        destination = directory / 'reporting_snapshot' / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        reporting_manifest[relative] = hashlib.sha256(source.read_bytes()).hexdigest()
    dump(directory / 'reporting_sha256.json', reporting_manifest)
    development_note = ''
    if (directory / 'development_history.json').exists():
        history = json.loads((directory / 'development_history.json').read_text())
        diagnostic_links = ' · '.join(f'<a href="{escape(item["directory"])}/index.html">调试中止记录 {i+1}</a>'
                                     for i,item in enumerate(history.get('diagnostics', [])))
        development_note = f'''<p>同一固定任务此前的{diagnostic_links}原始数据保留，不计为成功；
<a href="development_history.json">修正与运行历史</a>列出实际改动。未更换任务、出生位置或目标描述。</p>'''
    original = next(t for t in json.loads((Path(__file__).resolve().parents[1] / 'uav_search/task_map/val_tasks.json').read_text())
                    if t['task_id'] == task['task_id'])
    integrity = {'events': len(events), 'event_counts': dict(counts), 'rpc_method_counts': dict(rpc_counts),
        'artifact_count': len(artifact_refs), 'artifact_errors': artifact_errors,
        'orphan_responses': orphan_responses, 'unfinished_requests': unfinished_requests,
        'original_official_task_unchanged': task == original,
        'all_policy_steps_captured': counts['policy_decision'] == performance['issued_control_steps'],
        'all_committed_maps_captured': counts['map_commit'] == performance['semantic_updates'],
        'application_payloads_only': True, 'authorization_headers_archived': False,
        'note': '录制包含磁盘写入开销；启动失败、重试、进程退出时未完成的请求均保留。未进行网络包抓取。'}
    dump(trace / 'integrity.json', integrity)
    dump(trace / 'artifact_manifest.json', artifact_refs)
    dump(directory / 'demo_result.json', {'task': task, 'result': performance, 'mechanisms': mission, 'trace': integrity})
    method_table = ''.join(f'<tr><td>{escape(k)}</td><td>{v}</td></tr>' for k,v in rpc_counts.most_common())
    event_table = ''.join(f'<tr><td>{escape(k)}</td><td>{v}</td></tr>' for k,v in counts.most_common())
    outcome = '完成目标搜索与接近' if performance['task_complete'] else '本轮未完成目标搜索'
    dump(directory / 'official_task_original.json', original)
    (directory / 'index.html').write_text(f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<title>APEX 官方固定任务 {task['task_id']} · 全流程数据 Demo</title>
<style>body{{max-width:1200px;margin:36px auto;padding:0 22px;background:#101827;color:#e2eaf4;font:16px/1.65 system-ui}}a{{color:#77d9eb}}video{{width:100%}}img{{max-width:100%}}details{{background:#1c293e;padding:12px;margin:12px 0}}details img{{max-height:280px;max-width:48%;object-fit:contain}}pre{{white-space:pre-wrap;overflow-wrap:anywhere;font-size:13px}}table{{border-collapse:collapse;width:100%}}td,th{{text-align:left;padding:8px;border-bottom:1px solid #34435a}}.stats{{display:flex;gap:24px;flex-wrap:wrap}}.stats b{{font-size:24px}}input{{padding:10px;width:95%}}</style>
<h1>官方固定任务 {task['task_id']}：湖区垃圾箱自主搜索</h1>
<p>{outcome} · 终止原因 {escape(performance['termination_reason'])}。固定官方验证任务，原始出生点和英文描述不变，200 步主循环预算；现有权重推理，无训练。本页展示一个完整运行及其数据交互，不开展全套评估。</p>
{development_note}
<p><a href="official_task_original.json">官方原始任务</a> · <a href="mission_profile.json">实际配置与工程增强</a> · <a href="source_manifest.json">代码与模型指纹</a> · <a href="demo_result.json">完整结果</a> · <a href="trace/integrity.json">数据完整性检查</a> · <a href="trace/replay_validation.json">建图与策略离线重放核验</a></p>
<blockquote>{escape(task['description'])}</blockquote>
<div class="stats"><span>实际路径 <b>{performance['actual_path_length_m']:.1f} m</b></span><span>最终目标距离 <b>{performance['navigation_error_m']:.2f} m</b></span><span>飞行时长 <b>{performance['flight_elapsed_s']:.1f} s</b></span><span>动作 <b>{performance['control_steps']}/200</b></span><span>碰撞 <b>{performance['collision_events']}</b></span></div>
<video controls preload="metadata" src="demo.mp4" poster="demo.png"></video>
<p>视频为 1 倍速，保留模型加载、推理与等待。另有 <a href="mission.html">候选确认与并行时间线</a>、<a href="performance.html">本次运行明细</a>、<a href="flight_telemetry.jsonl">10 Hz 真实轨迹</a>。</p>
<h2>实际流程与保存的数据</h2>
<p>AirSim RGB-D / 位姿 → Qwen 对象与相关分数 → Grounding DINO 目标框 → SAM 掩码 → 深度反投影与三维记忆 → PPO 地图裁剪、归一化与动作 → 飞行 RPC。{grounding_note}</p>
<p>语义地图 {counts['map_commit']} 轮，目标检测 {counts['target_dino']} 轮，PPO 决策 {counts['policy_decision']} 次，HTTP 请求 {counts['http_request']} 次；原始事件 {len(events)} 条、二进制/数组数据 {len(artifact_refs)} 份。数据记录为应用层参数和返回值，鉴权头省略。保存操作会增加运行开销。</p>
<p>{control_note}官方标签为 Medium，参考路径为 89 m；长路径不能单独代表难度。本次单任务演示不声称达到论文整体性能。标注坐标只用于记录和结果验收，不参与航点或动作选择。</p>
<p>全部启用项和具体阈值见实际配置，实际触发次数见本次运行明细；未触发的配置不能算成功原因。<a href="reporting_sha256.json">报告生成代码指纹</a>与运行前源码快照分别保存。</p>
<h2>每次发送给千问的数据及原始返回</h2>{''.join(http_cards)}
<h2>每步 PPO 输入与动作</h2><p>动作编号：0 前进，1 左转，2 右转，3 掉头，4 上升，5 下降。JSON 引用的 artifact 路径相对于 trace/；NPZ 中 data 为无损保存的数组。</p>
<table><tr><th>步</th><th>时间</th><th>地图版本</th><th>地图年龄</th><th>PPO → 执行</th><th>来源</th><th>数据</th></tr>{''.join(policy_rows)}</table>
<h2>实际发送的飞行命令</h2><p><a href="trace/inspect/flight_commands.json">全部命令、原始参数和完成响应</a>。包括起飞初始化、扫视旋转、悬停和最终接近，不能与主循环动作数量混用。</p>
<table><tr><th>时间</th><th>RPC 方法</th><th>实际参数</th><th>响应</th></tr>{command_rows}</table>
<h2>感知、建图与控制中间结果</h2><input id="filter" placeholder="筛选，例如 map_commit、target_grounding、semantic_segmentation">
<table id="evidence"><tr><th>时间</th><th>进程</th><th>阶段</th><th>内容</th><th>数据</th></tr>{''.join(evidence_rows)}</table>
<h2>传输与文件核验</h2><p><a href="trace/timeline.csv">跨进程时间线 CSV</a> · <a href="trace/artifact_manifest.json">全部数据文件及指纹</a> · <a href="mission_events.jsonl">任务事件</a>。完整 RPC 请求与响应在 trace/events_*.jsonl 中，按 id / request_id 关联，含图像字节、深度、位姿、相机设置和具体飞行参数。</p>
<table><tr><th>AirSim RPC 方法</th><th>调用次数</th></tr>{method_table}</table>
<details><summary>记录种类与数量</summary><table>{event_table}</table></details>
<p>引用文件错误 {len(artifact_errors)}；无请求的响应 {len(orphan_responses)}；结束时未配对请求 {len(unfinished_requests)}（详见完整性 JSON，可能来自进程结束时取消）。
<a href="https://github.com/4amGodvzx/apex/blob/main/uav_search/task_map/val_tasks.json">官方任务来源</a> · <a href="https://arxiv.org/html/2602.00551v1">论文</a></p>
<script>document.getElementById('filter').addEventListener('input',e=>document.querySelectorAll('#evidence tr[data-kind]').forEach(r=>r.hidden=!r.innerText.toLowerCase().includes(e.target.value.toLowerCase())));</script></html>''')
    print(json.dumps(integrity, ensure_ascii=False, indent=2))
    print(directory / 'index.html')


if __name__ == '__main__':
    main()
