"""Report experiment completion as task achievement, not process exhaustion."""
import argparse
import base64
from html import escape
import json
import mimetypes
from pathlib import Path
import shutil

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def read_json(path):
    return json.loads(Path(path).read_text())


def embedded_asset(path):
    """A file URL that survives copying just the HTML to another computer."""
    path = Path(path)
    mime = mimetypes.guess_type(path.name)[0] or 'application/octet-stream'
    return f'data:{mime};base64,' + base64.b64encode(path.read_bytes()).decode('ascii')


def portable_html(document, directory):
    """Inline report illustrations and small downloadable metadata, never video."""
    from html.parser import HTMLParser

    class Embedder(HTMLParser):
        def __init__(self):
            super().__init__(convert_charrefs=False)
            self.parts = []

        def handle_starttag(self, tag, attrs):
            updated = []
            download = None
            for key, value in attrs:
                if value and (tag == 'img' and key == 'src' or key == 'poster'
                              or tag == 'a' and key == 'href'):
                    path = directory / value
                    if not value.startswith(('data:', 'http:', 'https:', '#')) and path.is_file():
                        if path.suffix.lower() in {'.png', '.jpg', '.jpeg', '.json'}:
                            value = embedded_asset(path)
                            if tag == 'a':
                                download = path.name
                updated.append((key, value))
            if download and not any(k == 'download' for k, _ in updated):
                updated.append(('download', download))
            self.parts.append('<' + tag + ''.join(
                ' ' + k if v is None else f' {k}="{escape(v, quote=True)}"'
                for k, v in updated) + '>')

        def handle_endtag(self, tag):
            self.parts.append(f'</{tag}>')

        def handle_data(self, data):
            self.parts.append(data)

        def handle_entityref(self, name):
            self.parts.append(f'&{name};')

        def handle_charref(self, name):
            self.parts.append(f'&#{name};')

        def handle_decl(self, declaration):
            self.parts.append(f'<!{declaration}>')

        def handle_comment(self, data):
            self.parts.append(f'<!--{data}-->')

    parser = Embedder()
    parser.feed(document)
    parser.close()
    return ''.join(parser.parts)


def confirmation_crops(directory, confirmations, all_verified):
    """Display crops from the exact saved RGB observation, retaining full context."""
    from PIL import Image
    observations = []
    for stream in (directory / 'trace').glob('events_*.jsonl'):
        for line in stream.open():
            event = json.loads(line)
            if event['kind'] == 'camera_observation' and event.get('process') == 'Detection':
                observations.append(event)
    images = []
    for ordinal, event in enumerate(confirmations):
        if event is None:
            continue
        index = next(i+1 for i,e in enumerate(all_verified) if e is event)
        context = directory / 'candidates' / f'{index:03d}.jpg'
        if not context.exists():
            continue
        position = np.asarray(event['view']['position'])
        matches = [o for o in observations if 0 <= o['time']-event['captured_at'] < 2
                   and np.linalg.norm(np.array([o['camera_position'][k] for k in
                       ['x_val','y_val','z_val']])-position) < .01]
        display = context
        if matches:
            observation = min(matches, key=lambda o: o['time']-event['captured_at'])
            metadata = read_json(context.with_suffix('.json'))
            image = Image.open(directory / 'trace' / observation['rgb']['artifact']).convert('RGB')
            x1,y1,x2,y2 = metadata['detection']['box']
            padding = max(x2-x1,y2-y1)*.25
            bounds = (max(0,int(x1-padding)),max(0,int(y1-padding)),
                      min(image.width,int(x2+padding+1)),min(image.height,int(y2+padding+1)))
            crop = image.crop(bounds)
            crop.thumbnail((768,768))
            if max(crop.size)<512:
                crop=crop.resize(tuple(max(1,round(v*512/max(crop.size))) for v in crop.size))
            display = directory / f'confirmation_{ordinal+1}.png'
            crop.save(display)
        images.append((ordinal,event,display.relative_to(directory).as_posix(),context.relative_to(directory).as_posix()))
    return images


def assess_experiment(directory):
    directory = Path(directory)
    task = read_json(directory / 'task.json')
    profile = read_json(directory / 'mission_profile.json')
    metrics = read_json(directory / 'performance.json')
    status = read_json(directory / 'runtime_status.json')
    events = [json.loads(line) for line in (directory / 'mission_events.jsonl').read_text().splitlines()]
    official = next(t for t in read_json(ROOT / 'uav_search/task_map/val_tasks.json') if t['task_id']==task['task_id'])
    kind = lambda name: [e for e in events if e['kind']==name]
    confirmed = kind('target_confirmed')
    views = confirmed[-1]['views'] if confirmed else []
    baseline = min((float(np.linalg.norm(np.array(a['position'])-b['position']))
                    for i,a in enumerate(views) for b in views[i+1:]), default=0.)
    grounding = kind('candidate_grounding_assessed')
    historical_appearance = bool(profile.get('verification_confidence')) and not grounding
    candidates = kind('candidate_verified') if historical_appearance else grounding
    positives = [e for e in candidates if e.get('match') is True
                 and (not historical_appearance or e.get('confidence', 0) >= profile['verification_confidence'])]
    segments = kind('target_approach_segment')
    populated = False
    if (directory / 'latest_maps.npz').exists():
        with np.load(directory / 'latest_maps.npz') as maps:
            populated = all(np.count_nonzero(maps[name])>0 for name in ['attraction','exploration','obstacle'])
    observed_starts = kind('initial_observation_climb')
    original_spawn_used = bool(observed_starts and np.allclose(
        observed_starts[0]['start'], official['start_position'], atol=.01, rtol=0))
    structure_supported = (not historical_appearance or not profile.get('verify_required_attributes') or
        bool(views) and all(any(
            np.linalg.norm(np.asarray(e.get('view',{}).get('position',[1e9]*3))-view['position'])<.01
            and all(e.get('evidence',{}).get(k) is True for k in ['material_match','structure_match','placement_match'])
            for e in positives) for view in views))
    wall_evidence=confirmed[-1].get('depth_wall_evidence') if confirmed else None
    walls_supported=bool(wall_evidence and wall_evidence.get('support',{}).get('supported') is True
        and wall_evidence['support'].get('vertical_pixels',0)>=3
        and wall_evidence['support'].get('vertical_fraction',0)>=.2
        and np.linalg.norm(np.asarray(wall_evidence['point'])-confirmed[-1].get('candidate',[1e9]*3))<=profile.get('confirmation_position_tolerance_m',5))
    checks = {
        'official_start_and_description_unchanged': task==official and profile['description']==official['description'] and original_spawn_used,
        'visible_target_structure_supported': structure_supported,
        'real_depth_supports_enclosing_walls': not profile.get('require_depth_walls') or walls_supported,
        'target_scale_supported_by_actual_depth': not profile.get('candidate_max_extent_m') or bool(views) and all(
            v.get('candidate_extent_m') and max(v['candidate_extent_m'])<=profile['candidate_max_extent_m'] for v in views),
        'camera_and_semantic_memory_initialized': populated and status.get('planning_cycles',0)>=1,
        'search_and_policy_executed': status.get('detection_cycles',0)>=1 and metrics['control_steps']>=1,
        'two_positive_appearance_checks': len(positives)>=2 and len(views)>=2 and bool(metrics['target_confirmed']),
        'genuinely_different_observing_positions': baseline>=profile['confirmation_baseline_m'],
        'three_stage_final_approach_completed': {e['segment'] for e in segments}=={0,1,2},
        'actual_final_distance_under_10m': metrics['navigation_error_m']<profile['success_distance_m'],
        'collision_free': metrics['collision_free'] is True,
        'successful_goal_termination': metrics['termination_reason']=='detection_success',
        'within_action_budget': 0<metrics['control_steps']<=profile['max_steps'],
        'no_worker_failure_or_manual_interruption': not metrics.get('operational_error') and not metrics.get('development_interruption'),
    }
    success = bool(metrics['task_complete'] and all(checks.values()))
    return {'success':success, 'task_id':task['task_id'], 'checks':checks,
            'appearance_confirmation_baseline_m':baseline, 'confirmation_views':views,
            'positive_checks':positives, 'approach_segments':segments,
            'candidate_checks':candidates, 'historical_appearance':historical_appearance,
            'metrics':metrics, 'official_task':task, 'profile':profile,
            'events':events, 'failure_is_not_complete':True}


def write_experiment_report(directory):
    directory = Path(directory)
    result = assess_experiment(directory)
    metrics, profile, task, events = (result[k] for k in ['metrics','profile','official_task','events'])
    samples = [json.loads(line) for line in (directory / 'flight_telemetry.jsonl').read_text().splitlines()]
    start = samples[0]['time']
    kind = lambda name: [e for e in events if e['kind']==name]
    checks = result['checks']
    confirmations = kind('target_confirmed')
    views = result['confirmation_views']
    relevant_positive = []
    if confirmations:
        final_point = np.array(confirmations[-1]['candidate'])
        for view in views:
            match = next((e for e in result['positive_checks']
                          if np.linalg.norm(np.array(e['view']['position'])-view['position'])<.01
                          and np.linalg.norm(np.array(e['candidate'])-final_point)<=profile['confirmation_position_tolerance_m']), None)
            if match:
                relevant_positive.append(match)
    first_positive = relevant_positive[0] if relevant_positive else None
    last_positive = relevant_positive[-1] if relevant_positive else None
    elapsed = lambda event: max(0., event['time']-start) if event else None
    timestamp = lambda event: f"{elapsed(event):.1f} s" if event else '未完成'
    maps = kind('semantic_map_committed')
    choices = kind('action_selected')
    reused = sum(choices[i]['map_version']==choices[i-1]['map_version'] for i in range(1,len(choices)))
    rejected = [e for e in result['candidate_checks'] if not e.get('match')]
    method = '外观核对' if result['historical_appearance'] else 'RGB-D 检测与定位'
    first_check_purpose = ('确认候选的外观与官方描述相符。' if result['historical_appearance']
                           else '用开放词汇检测和深度获取候选目标的三维位置。')
    search_action = ('根据初始位姿与地图可用范围自动生成覆盖区域，逐区移动并从不同朝向、俯视角检查。'
                     '每步实际计算 PPO 的局部动作建议，覆盖调度与实时深度约束决定最终执行动作；遇到障碍时脱困或跳过不可达区域。'
                     if profile.get('coverage_search') else
                     '无人机从多个朝向和俯视角搜索。PPO 根据三维地图给出动作建议，深度约束保证动作可行；搜索调度访问已观察区域。')
    if profile.get('vlm_multiscale'):
        search_action += ' 同时检查整幅画面和四块通用重叠局部图，提高小型目标的发现机会，合并重复候选。'
    if profile.get('candidate_max_extent_m'):
        search_action += f" 用真实深度估算候选跨度，排除大于 {profile['candidate_max_extent_m']:g} m 的明显超尺度对象；此为箱体类别的工程尺度先验。"
    if profile.get('detector_color_hint')=='green':
        search_action += (' 根据描述中的绿色补充图像区域，结合真实深度中的竖直表面安排复核优先级，'
            '避免小箱体被大棚顶挤出候选列表；颜色区域只作为待观察候选，不算目标识别。')
    if profile.get('scan_finish_unconfirmed'):
        search_action += ' 未确认的近看提示不会提前打断整轮扫视，扫视完成后再观察选中的候选。'
    if result['historical_appearance'] and profile.get('inspection_recheck'):
        search_action += ' 细节不足的小型候选可先提出近看请求；近看提示不计入目标确认，随后仍需正式外观核对。'
    if profile.get('require_depth_walls'):
        search_action += ' 结合颜色表面与真实深度法向检查侧壁，排除绿色平面；正式确认必须有同一三维候选的侧壁证据。'
    if profile.get('track_visual_candidates'):
        search_action += ' 近看时把已有三维候选投影到新画面，结合新深度继续跟踪并独立检测。'
    if profile.get('inspect_structural_reference_view'):
        search_action += (' 对已提出近看请求且有真实侧壁证据的疑似箱体，保存本轮观察位姿，沿该观察射线靠近取景，'
            '必要时尝试侧向换位。该动作只获取更清晰的新观察，不增加确认次数，且不改变独立观测要求。')
    search_action += (' 除独立 DINO 检测外，视觉语言模型可提出真实图像中的候选区域，再由实际深度定位。区域提议不算确认。')
    second_view_action = '控制器朝视觉估计区域进行受深度约束的观察接近，持续采集新画面并重新检测、核对；两个观察位置必须达到配置的平移基线要求。'
    reference_runs = kind('reference_observation_started')
    if any(e.get('purpose', 'appearance_confirmation') in ('appearance_confirmation', 'grounding_confirmation')
           for e in reference_runs):
        second_view_action = ('保存本轮首次确认时的实际相机位姿，依照该观察射线生成新的观察位置，'
            '必要时尝试侧向换位。移动前用实时深度检查路径，换位后恢复首次观察的镜头朝向，采集新画面并重新核对。'
            '观察位置来自本轮视觉记忆，未使用标注目标航点；至少达到配置的平移基线才能计为第二次确认。')
    elif any(e.get('purpose')=='unconfirmed_structural_observation' for e in reference_runs):
        second_view_action = ('控制器根据本轮疑似箱体的实际观察位姿，沿观察射线靠近取景，必要时尝试侧向换位，'
            '每次移动前检查深度净空。不同实际位置采集的新画面分别进行独立确认；'
            '首次与第二次通过的核对可以发生在同一轮主动取景过程中。近看提示和侧壁证据不计作目标确认。')
    failed_reobservations=[e for e in kind('reference_observation_finished') if e.get('confirmed') is False]
    if (first_positive and last_positive and failed_reobservations
        and any(first_positive['time']<e['time']<last_positive['time'] for e in failed_reobservations)):
        second_view_action += (' 首次定点换位未取得第二次有效核对，控制器恢复搜索并保留首次确认；'
            '在后续覆盖区域重新看见候选，进行新一轮受深度约束的近看，取得第二次有效核对后才进入最终接近。')
    approach_action = ('先保持或调整安全巡航高度，再横向移动到视觉估计目标附近的接近点，'
        '最后下降到估计目标上方约 5 m 的高度。若配置侧向间隔，则保留该间隔，最终仍按实际三维距离验收。'
        '三个阶段分别记录实际起止位置；导航使用视觉估计点。')
    if profile.get('approach_depth_guard'):
        approach_action += (' 下降前把镜头转向正下方，用真实深度核对整段下降所需净空及 1.5 m 余量；'
            '若有遮挡，则在视觉目标周围生成并检查其他接近点，只有净空与预期距离同时通过才下降。')
    stages = [
        {'name':'初始化与起飞', 'done':checks['official_start_and_description_unchanged'], 'time':'0 s 起',
         'purpose':'从固定官方任务出发，建立真实飞行、相机和控制连接。',
         'action':f"使用官方原始出生点和完整自然语言描述；起飞后上升 {profile.get('initial_climb_m',0):g} m，以获得越过低矮遮挡的观察视角。加载已有 PPO、Grounding DINO、SAM 和已配置的视觉语言模型。",
         'outcome':'任务定义和起点已核对，未向导航提供标注目标航点。'},
        {'name':'环境理解与三维记忆', 'done':checks['camera_and_semantic_memory_initialized'], 'time':timestamp(maps[0] if maps else None),
         'purpose':'把看到的场景变成可持续使用的搜索记忆。',
         'action':'视觉语言模型识别当前画面的对象和相关性，DINO 与 SAM 提取空间区域，再结合真实深度和相机位姿构建吸引力、探索、障碍三张地图。',
         'outcome':f"实际更新 {metrics['semantic_updates']} 轮语义地图；相邻动作有 {reused} 次复用同一版记忆，障碍信息另按新深度更新。"},
        {'name':'主动搜索与排除干扰', 'done':checks['search_and_policy_executed'], 'time':f"首次确认前：{timestamp(first_positive)}",
         'purpose':'从遮挡场景中发现候选，同时避免把相似物当成目标。',
         'action':search_action,
         'outcome':f"实际完成 {len(kind('panorama_view'))} 次定向观察、{metrics['detector_cycles']} 轮独立检测，有 {len(rejected)} 次候选检查未取得独立确认。"
                   +(f"到达 {len(kind('coverage_region_reached'))} 个覆盖观察区域，遇到 {len(kind('coverage_region_skipped'))} 个不可达区域。" if profile.get('coverage_search') else '')
                   +'目标确认后转入接近，不再继续遍历无关区域。'},
        {'name':'首次候选确认', 'done':first_positive is not None, 'time':timestamp(first_positive),
         'purpose':first_check_purpose,
         'action':'对真实相机候选提供带框上下文和干净放大裁剪，核对材质、封闭箱体与盖体、放置关系；排除棚顶和面板，不臆造不可见的轮子或铰链；用候选中心附近的真实深度反投影得到观察目标点。',
         'outcome':f"首次通过{method}，置信度 {first_positive['confidence']:.2f}；此时仅获得一次有效核对，仍须另一位置的有效复核。" if first_positive else '尚无通过的目标确认。'},
        {'name':'改变位置并再次确认', 'done':checks['two_positive_appearance_checks'] and checks['genuinely_different_observing_positions'], 'time':timestamp(last_positive),
         'purpose':'从新的实际观察位置复核，避免依赖同一帧或只转动镜头。',
         'action':second_view_action,
         'outcome':f"同一目标获得两次通过的{method}，实际相机位置相距 {result['appearance_confirmation_baseline_m']:.2f} m。" if checks['two_positive_appearance_checks'] else '尚未取得足够的独立位置确认。'},
        {'name':'安全接近目标', 'done':checks['three_stage_final_approach_completed'] and checks['actual_final_distance_under_10m'], 'time':timestamp(kind('target_approach_finished')[-1] if kind('target_approach_finished') else None),
         'purpose':'把视觉确认转化为实际到达目标附近。',
         'action':approach_action,
         'outcome':('三段接近均已执行；' if checks['three_stage_final_approach_completed'] else '最终接近尚未全部执行；')
                   +f"以独立标注作结果验收，最终三维距离 {metrics['navigation_error_m']:.2f} m，要求 <{profile['success_distance_m']:g} m。"},
        {'name':'成功停止与最终验收', 'done':result['success'], 'time':timestamp(kind('mission_finished')[-1] if kind('mission_finished') else None),
         'purpose':'只在找到目标并实际接近后结束实验。',
         'action':'核对目标确认、独立观察位置、最终实际距离、碰撞、动作预算和终止原因。达到步数上限、人工中止或仅技术链路正常，都不能替代成功验收。',
         'outcome':f"终止原因 {metrics['termination_reason']}；{'无碰撞，完整成功验收通过。' if result['success'] else '成功验收未通过。'}"},
    ]
    result['stages'] = stages
    result['stages_completed'] = sum(s['done'] for s in stages)
    result['stages_required'] = len(stages)
    (directory / 'experiment_result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    summary = {k: result[k] for k in ['success', 'task_id', 'checks', 'stages',
               'stages_completed', 'stages_required', 'metrics', 'appearance_confirmation_baseline_m']}
    (directory / 'experiment_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    # The chart must exist before it is embedded, including on the first export.
    plot_flow(directory, samples, result, start)
    images = []
    all_verified = result['candidate_checks']
    for ordinal,event,display,context in confirmation_crops(directory,[first_positive,last_positive],all_verified):
        images.append(f'<figure><img src="{display}" alt="第 {ordinal+1} 次确认的真实目标裁剪"><figcaption>第 {ordinal+1} 次确认 · {timestamp(event)} · confidence {event["confidence"]:.2f} · 真实画面裁剪放大</figcaption><details><summary>展开完整相机画面</summary><img src="{context}" alt="第 {ordinal+1} 次确认的完整带框上下文"></details></figure>')
    stage_html = ''.join(f'''<section id="stage-{i+1}"><div class="phase">阶段 {i+1} · {s['time']} · {'完成' if s['done'] else '未完成'}</div>
<h2>{s['name']}</h2><p>{s['purpose']}</p><p>{s['action']}</p><p class="outcome">{s['outcome']}</p></section>''' for i,s in enumerate(stages))
    criterion_names = {
        'official_start_and_description_unchanged':'官方原始起点和描述',
        'visible_target_structure_supported':'目标材料、箱体结构和放置关系复核',
        'real_depth_supports_enclosing_walls':'真实深度支持箱体侧壁',
        'target_scale_supported_by_actual_depth':'实际深度支持合理箱体尺度',
        'camera_and_semantic_memory_initialized':'真实相机与三维记忆',
        'search_and_policy_executed':'实际搜索和动作推理',
        'two_positive_appearance_checks':'同一目标两次独立确认',
        'genuinely_different_observing_positions':'不同实际位置观察',
        'three_stage_final_approach_completed':'三段最终接近全部执行',
        'actual_final_distance_under_10m':'最终实际距离小于 10 m',
        'collision_free':'全程无碰撞', 'successful_goal_termination':'以成功原因停止',
        'within_action_budget':'主循环动作在预算内',
        'no_worker_failure_or_manual_interruption':'无进程错误或人工中止'}
    criterion_html = ''.join(f'<tr><td>{criterion_names[k]}</td><td>{"通过" if v else "未通过"}</td></tr>' for k,v in checks.items())
    final_view_html = ('<p><a href="final_target_view.png">最终接近后的实际目标画面</a></p>'
                       '<img src="final_target_view.png" alt="接近完成后的真实相机画面">'
                       if (directory/'final_target_view.png').exists() else '')
    raw_index = directory/'index.html'
    if raw_index.exists() and '全流程数据 Demo' in raw_index.read_text():
        shutil.copy2(raw_index, directory/'trace.html')
    heading = '实验成功：已找到、确认并接近目标' if result['success'] else '实验未成功：仍需完成目标搜索与接近'
    workflow = read_json(directory/'workflow_manifest.json') if (directory/'workflow_manifest.json').exists() else None
    chapter_html = ''
    if workflow:
        def clock(value):
            return f'{int(value)//60:02d}:{int(value)%60:02d}'
        for chapter in workflow['chapters']:
            original = chapter['source_start_s']
            chapter_html += (f'<section class="chapter"><strong>{escape(chapter["title"])}</strong>'
                             f'<p>{escape(chapter["description"])}</p>'
                             f'<p class="phase">飞行记录 {clock(original)}'
                             + (f'–{clock(chapter["source_end_s"])} · {chapter["speed"]:g} 倍速' if chapter['kind']=='clip' else ' · 证据静帧')
                             + f'</p><button data-mode="workflow" data-seek="{chapter["summary_start_s"]}">流程视频 {clock(chapter["summary_start_s"])}</button> '
                             f'<button data-mode="original" data-seek="{original}">查看原速对应段</button></section>')
    movie = 'workflow_demo.mp4' if workflow else 'demo.mp4'
    poster = 'workflow_poster.jpg' if (directory/'workflow_poster.jpg').exists() else 'demo.png'
    player_script = r'''
const player=document.getElementById('movie'), statusText=document.getElementById('video-status');
const files={workflow:'workflow_demo.mp4',original:'demo.mp4'};
function showVideo(mode,seconds=0){
  if(player.dataset.mode!==mode){player.pause();player.src=files[mode];player.dataset.mode=mode;player.load();}
  document.getElementById('video-kind').value=mode;
  const seek=()=>{player.currentTime=Math.min(seconds,Math.max(0,player.duration-.1));player.play().catch(()=>{});};
  if(player.readyState>=1)seek();else player.addEventListener('loadedmetadata',seek,{once:true});
}
document.querySelectorAll('button[data-mode]').forEach(b=>b.addEventListener('click',()=>showVideo(b.dataset.mode,Number(b.dataset.seek||0))));
player.addEventListener('error',()=>{player.hidden=true;document.getElementById('video-cover').hidden=false;statusText.textContent='未加载视频，当前显示内嵌的成功证据封面。请将流程 MP4 与 HTML 放在同一文件夹，或选择本地视频；全部图文证据仍可直接查看。';});
player.addEventListener('loadedmetadata',()=>{player.hidden=false;document.getElementById('video-cover').hidden=true;statusText.textContent=player.dataset.mode==='workflow'?'当前播放：中文流程讲解版（各段倍速已标明，证据静帧单独标记）。':'当前播放：完整原速录像。';});
document.getElementById('video-kind').addEventListener('change',e=>showVideo(e.target.value));
document.getElementById('local-video').addEventListener('change',e=>{
  const file=e.target.files[0];if(!file)return;
  const mode=file.name==='workflow_demo.mp4'?'workflow':file.name==='demo.mp4'?'original':document.getElementById('video-kind').value;
  if(files[mode].startsWith('blob:'))URL.revokeObjectURL(files[mode]);
  files[mode]=URL.createObjectURL(file);player.dataset.mode='';showVideo(mode);
});
'''
    document = f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>task {task['task_id']} · 成功实验流程</title><style>
html{{background:#fff;color-scheme:light}}body{{max-width:1120px;margin:38px auto;padding:0 24px;background:#fff;color:#202b3c;font:17px/1.8 system-ui}}a{{color:#155e96}}h1{{font-size:31px}}h2{{font-size:23px}}video{{width:100%;border:1px solid #d6dfe8;border-radius:12px;background:#fff}}section{{background:#fff;border:1px solid #d6dfe8;padding:20px 26px;border-radius:12px;margin:20px 0}}.phase{{color:#526578;font-size:15px}}.outcome{{font-weight:600;color:#116443}}.stats{{display:flex;gap:28px;flex-wrap:wrap;padding:18px 0}}.stats b{{display:block;font-size:26px;color:#116443}}.photos{{display:flex;gap:16px}}figure{{margin:0;width:50%}}img{{max-width:100%;border-radius:8px}}table{{width:100%;border-collapse:collapse}}td{{padding:8px 12px;border-bottom:1px solid #d6dfe8}}details{{margin-top:25px}}blockquote{{border-left:3px solid #82a9c6;padding-left:18px;color:#526578}}.flow{{font-size:17px;color:#116443}}button,select,input::file-selector-button{{font:inherit;font-size:15px;background:#fff;color:#155e96;border:1px solid #aabccf;padding:7px 11px;border-radius:6px;cursor:pointer}}button:hover{{background:#edf5fc}}.chapters{{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px}}.chapter{{margin:0;padding:16px}}.chapter p{{margin:7px 0}}.portable{{border-left:4px solid #2977a7;padding:12px 18px;background:#f3f8fc}}@media(max-width:700px){{body{{padding:0 16px}}.photos{{display:block}}figure{{width:100%;margin:16px 0}}.chapters{{grid-template-columns:1fr}}}}</style>
<h1>{heading}</h1><p>官方固定 CabinLake task {task['task_id']}：按自然语言寻找带深色盖体的风化绿色垃圾箱。保留官方起点和目标描述，使用已有模型，无训练。需要在水上建筑、栈道和相似绿色棚顶之间搜索小型箱体，排除干扰，再换位确认并实际接近。成功以真实飞行结果验收。</p>
<p class="outcome">终止原因 <code>{escape(metrics['termination_reason'])}</code> · 完成阶段 {result['stages_completed']} / {len(stages)} · 独立验收 {sum(checks.values())} / {len(checks)}</p>
<p>任务来自官方验证集，难度标注 {escape(task.get('difficulty','未提供'))}，参考路径 {task.get('geodesic_distance','未提供')} m。本次只跑这个固定任务，主循环最多 {profile['max_steps']} 步。</p>
<div class="stats"><span>流程完成<b>{result['stages_completed']} / {len(stages)}</b></span><span>最终距离<b>{metrics['navigation_error_m']:.2f} m</b></span><span>碰撞<b>{metrics['collision_events']}</b></span><span>飞行耗时<b>{metrics['flight_elapsed_s']:.1f} s</b></span><span>主循环动作<b>{metrics['control_steps']} / {profile['max_steps']}</b></span><span>实际路径<b>{metrics['actual_path_length_m']:.1f} m</b></span></div>
<p class="flow">初始化 → 理解环境与建图 → 主动搜索 → 首次确认 → 换位复核 → 安全接近 → 成功停止</p>
<nav><a href="#success-evidence">直接看成功证据</a> · <a href="#stages">完整实验流程</a> · <a href="#acceptance">最终验收</a></nav>
<p class="portable">本页全部图片和验收附件已嵌入 HTML。只复制本 HTML 到 Windows，也能离线查看所有图文证据。视频请一并复制，或解压便携查看包后打开本页。</p>
<h2>先看实验怎样完成</h2>
<p>真实过程包含反复搜索：首次确认 → 换位复核未通过 → 恢复搜索 → 不同位置再次确认 → 三段接近 → 成功停止。中文流程视频标出了各段目的、结果和倍速；最终接近保持原速，确认画面另外以静帧展示。</p>
<video id="movie" data-mode="{'workflow' if workflow else 'original'}" controls preload="metadata" src="{movie}" poster="{poster}"></video>
<img id="video-cover" hidden src="{poster}" alt="成功实验封面：真实终点画面与验收结果">
<p id="video-status">图文证据无需额外文件；视频需要对应 MP4。</p>
<p><button data-mode="workflow">播放中文流程版</button> <button data-mode="original">播放完整原速录像</button></p>
<p><label>本地视频类型 <select id="video-kind"><option value="workflow" {'selected' if workflow else ''}>流程讲解版</option><option value="original" {'' if workflow else 'selected'}>完整原速录像</option></select></label> <label>选择本地 MP4 <input id="local-video" type="file" accept="video/mp4,video/*"></label></p>
<p><a href="experiment_summary.json">下载流程与验收摘要</a> · <a href="experiment_path.png">下载实际实验路径图</a></p>
<div class="chapters">{chapter_html}</div>
<p class="phase">章节时刻按飞行记录计；视频录制与飞行记录的起点有不足 1 秒偏差。证据图的采集早于异步复核返回，静帧分别注明采集和通过时刻。流程视频由本次成功实验的已有录像整理，未重新飞行。</p>
<p>本次采用发布 PPO、三模块异步架构及工程控制：主动观察、深度安全约束、视觉语言候选区域提议和两次位置确认。图像区域提议补足小目标漏检，候选必须在不同观察位置通过{method}，才能进入最终接近。目标标注仅用于结果验收，不参与航点或动作选择。这是经过调试的单任务工程演示，不是原论文策略的性能复现或无偏成功率测试。主循环步数不包含额外的主动观察与最终接近指令，完整运动均计入实际轨迹及视频。</p>
<blockquote>{escape(task['description'])}</blockquote>
<h2 id="success-evidence">成功证据</h2><div class="photos">{''.join(images)}</div>
<p>两次确认的实际位置基线为 {result['appearance_confirmation_baseline_m']:.2f} m；最终距离是机体实际终点与独立目标标注之间的三维距离，包含高度差。</p>
{final_view_html}
<h2 id="stages">整个实验实际如何完成</h2><p>下列时刻从本轮飞行记录开始计算。搜索与候选复核可以反复进行；只有两次有效位置确认齐备后才执行最终接近。下列阶段分别验收。</p>{stage_html}
<img src="experiment_path.png" alt="实际飞行路径、确认位置及最终目标距离">
<h2 id="acceptance">最终验收</h2><table>{criterion_html}</table>
<details><summary>附录：配置、模型与原始过程证据</summary><p>下列附件也已嵌入，可在离线页面直接下载。</p><p><a href="mission_profile.json">实际配置</a> · <a href="task.json">原始任务</a> · <a href="task_provenance.json">官方任务来源核对</a> · <a href="source_manifest.json">源码与模型指纹</a> · <a href="development_history.json">调试历史</a> · <a href="trace/replay_validation.json">建图与动作重放核验</a> · <a href="performance.json">实际轨迹验收明细</a></p><p>逐项模型与传输原始记录保留在服务器本次实验目录的 trace.html 与 trace/ 中；便携查看包集中提供实验流程、成功证据与流程视频。</p></details><script>{player_script}</script></html>'''
    (directory/'index.html').write_text(portable_html(document, directory), encoding='utf-8')
    return result


def plot_flow(directory, samples, result, start):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    positions = np.array([s['position'] for s in samples])
    target = np.array(result['official_task']['object_position'])
    times = np.array([s['time']-start for s in samples])
    fig, axes = plt.subplots(1,2,figsize=(13,4.8),constrained_layout=True)
    axes[0].plot(positions[:,0],positions[:,1],color='#236d89',label='Actual flight')
    axes[0].scatter(*positions[0,:2],marker='o',color='green',label='Start')
    axes[0].scatter(*positions[-1,:2],marker='s',color='purple',label='Finish')
    axes[0].scatter(*target[:2],marker='*',s=150,color='orange',label='Target annotation (evaluation only)')
    for i,view in enumerate(result['confirmation_views']):
        axes[0].scatter(*view['position'][:2],marker='D',s=55,label=f'Confirmation {i+1}')
    axes[0].set(xlabel='NED X (m)',ylabel='NED Y (m)',title='Observed search, confirmations and approach')
    axes[0].axis('equal');axes[0].legend(fontsize=8)
    axes[1].plot(times,np.linalg.norm(positions-target,axis=1),color='#236d89')
    axes[1].axhline(10,color='green',linestyle='--',label='Success threshold: 10 m')
    axes[1].set(xlabel='Actual elapsed time (s)',ylabel='3D distance to target (m)',title='Actual completion, including height difference')
    axes[1].legend()
    fig.savefig(directory/'experiment_path.png',dpi=160);plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    args = parser.parse_args()
    result = write_experiment_report(args.directory)
    print(json.dumps({k:result[k] for k in ['success','stages_completed','stages_required','checks']},ensure_ascii=False,indent=2))
    if not result['success']:
        raise SystemExit('Experiment failed: budget exhaustion and pipeline operation are not successful task completion.')


if __name__=='__main__':
    main()
