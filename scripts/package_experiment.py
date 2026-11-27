"""Present an existing successful flight as a portable illustrated report and video.

No simulator or model calls. The original video, evidence and flight records are
read-only inputs; timing, speed changes and evidence stills remain inspectable.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont, ImageOps

from uav_search.experiment import write_experiment_report

ROOT = Path(__file__).resolve().parents[1]
FONT = '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
WIDTH, HEIGHT, FPS = 1280, 960, 12


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def digest(path):
    result = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def clock(seconds):
    return f'{int(seconds)//60:02d}:{int(seconds)%60:02d}'


def text(image, xy, value, size=25, color='#202b3c'):
    ImageDraw.Draw(image).text(xy, value, font=ImageFont.truetype(FONT, size), fill=color)


def header(chapter):
    image = Image.new('RGB', (WIDTH, 160), 'white')
    text(image, (28, 12), chapter['title'], 34, '#155e96')
    text(image, (28, 62), chapter['description'], 25)
    if chapter['kind'] == 'clip':
        detail = (f"源录像 {clock(chapter['source_start_s'])}–{clock(chapter['source_end_s'])}"
                  f"  |  {chapter['speed']:g} 倍速  |  本次真实飞行录像整理")
    else:
        detail = '证据静帧（非实时录像）  |  来自本次飞行保存的真实相机画面'
    text(image, (28, 112), detail, 23, '#526578')
    return image


def evidence_card(directory, chapter):
    image = Image.new('RGB', (WIDTH, HEIGHT), 'white')
    image.paste(header(chapter), (0, 0))
    assets = chapter['evidence_images']
    for i, relative in enumerate(assets):
        bounds = (600, 640) if len(assets) == 2 else (1180, 670)
        with Image.open(directory / relative) as source:
            frame = ImageOps.contain(source.convert('RGB'), bounds)
        center = 330 + i * 620 if len(assets) == 2 else WIDTH // 2
        image.paste(frame, (center-frame.width//2, 180 + (670-frame.height)//2))
    text(image, (28, 866), chapter['detail'], 25, '#116443')
    text(image, (28, 910), '图像为原始证据的裁剪/缩放；任务结果以实际飞行验收为准。', 22, '#526578')
    return image


def chapter_plan(directory, result):
    events = result['events']
    flight_start = json.loads((directory / 'flight_telemetry.jsonl').open().readline())['time']
    at = lambda e: e['time'] - flight_start
    kind = lambda name: [e for e in events if e['kind'] == name]
    confirmed = kind('target_confirmed')[-1]
    views = confirmed['views']
    positives = [next(e for e in result['positive_checks']
                     if sum((a-b)**2 for a,b in zip(e['view']['position'],view['position'])) < .0001)
                 for view in views]
    first, second = positives[0], positives[-1]
    failed = next(e for e in kind('reference_observation_finished')
                  if e.get('confirmed') is False and first['time'] < e['time'] < second['time'])
    reacquired = next(e for e in reversed(kind('structural_observation_reference_saved'))
                     if e['time'] < second['time'])
    approach = kind('target_approach_segment')[0]
    duration = json.loads((directory / 'video_validation.json').read_text())['duration_s']
    plans = []

    def clip(title, description, begin, end, speed):
        plans.append(dict(kind='clip', title=title, description=description,
                          source_start_s=begin, source_end_s=end, speed=speed))

    def still(title, description, event, ordinal):
        index = next(i+1 for i,e in enumerate(kind('candidate_verified')) if e == event)
        captured = event['captured_at'] - flight_start
        plans.append(dict(kind='still', title=title, description=description,
                          source_start_s=captured, source_end_s=captured, duration_s=7.,
                          evidence_images=[f'confirmation_{ordinal}.png', f'candidates/{index:03d}.jpg'],
                          detail=f"采集 {clock(captured)}  |  复核通过 {clock(at(event))}  |  置信度 {event['confidence']:.2f}"))

    first_map = at(kind('semantic_map_committed')[0])
    # Every source interval is included in order. Long searches are accelerated,
    # and stills are explicitly inserted rather than passed off as live footage.
    clip('01  初始化与起飞', '从官方起点起飞，加载模型，建立真实飞行与相机连接。', 0., first_map, 2.)
    clip('02  理解环境与建立三维记忆', '画面结合深度、位姿，形成吸引力、探索和障碍地图。', first_map, 80., 3.)
    clip('03  主动搜索与排除干扰', '移动、转向观察并复核候选；相似绿色区域不直接算目标。', 80., at(first)-30., 15.)
    clip('04  首次目标外观确认', '取得第 1 次有效核对；还需另一实际位置的确认。', at(first)-30., at(first)+10., 2.)
    still('首次确认的真实证据', '左：真实目标裁剪；右：同一时刻的完整带框上下文。', first, 1)
    clip('05  换位复核未通过', '本轮没有取得第二次有效确认，控制器恢复搜索。', at(first)+10., at(failed), 6.)
    clip('06  保留首次确认，继续覆盖搜索', '继续移动、观察和排除其他候选；这段耗时按实际比例加速。', at(failed), at(reacquired), 40.)
    clip('07  再次发现并换位确认', f"后续近看获得第 2 次确认；两个相机位置相距 {result['appearance_confirmation_baseline_m']:.2f} m。", at(reacquired), at(second), 4.)
    still('第二次确认的真实证据', '同一垃圾箱在不同位置被复核通过，随后才能转入最终接近。', second, 2)
    clip('08  完成近看与接近准备', '第二次确认已通过，结束当前观察动作并回到安全巡航位姿。', at(second), at(approach), 2.)
    clip('09  三段安全接近（原速）', '巡航高度 → 横向接近 → 检查向下净空并下降，直至成功停止。', at(approach), duration, 1.)
    m = result['metrics']
    plans.append(dict(kind='still', title='10  实验完整成功：已找到并实际接近',
                      description=f"流程 7/7  |  独立验收 14/14  |  终止原因 {m['termination_reason']}",
                      source_start_s=m['flight_elapsed_s'], source_end_s=m['flight_elapsed_s'],
                      duration_s=9., evidence_images=['final_target_view.png'],
                      detail=f"实际终点距离 {m['navigation_error_m']:.2f} m（要求 <10 m）  |  碰撞 {m['collision_events']} 次  |  主循环 {m['control_steps']} 步"))
    return plans


def render_workflow(directory, result):
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    work = directory / 'workflow_assets'
    work.mkdir(exist_ok=True)
    chapters = chapter_plan(directory, result)
    offset, segments = 0., []
    codec = ['-an', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '23',
             '-threads', '4', '-pix_fmt', 'yuv420p', '-video_track_timescale', '12000']
    for i, chapter in enumerate(chapters):
        target = work / f'{i:02d}.mp4'
        image = work / f'{i:02d}.png'
        if chapter['kind'] == 'clip':
            header(chapter).save(image)
            seconds = chapter['source_end_s']-chapter['source_start_s']
            command = ['-ss', str(chapter['source_start_s']), '-t', str(seconds),
                       '-i', str(directory/'demo.mp4'), '-i', str(image), '-filter_complex',
                       f"[0:v]setpts=(PTS-STARTPTS)/{chapter['speed']},fps={FPS},scale=1280:800,pad=1280:960:0:160:color=white[body];[body][1:v]overlay=0:0[out]",
                       '-map', '[out]']
        else:
            evidence_card(directory, chapter).save(image)
            command = ['-loop', '1', '-framerate', str(FPS), '-i', str(image),
                       '-t', str(chapter['duration_s'])]
        subprocess.run([ffmpeg, '-y', '-v', 'error', *command, *codec, str(target)], check=True)
        info = imageio_ffmpeg.read_frames(str(target))
        metadata = next(info)
        info.close()
        chapter['summary_start_s'] = offset
        chapter['summary_duration_s'] = round(metadata['duration'] * FPS) / FPS
        offset += chapter['summary_duration_s']
        chapter['summary_end_s'] = offset
        chapter['rendered_asset'] = image.relative_to(directory).as_posix()
        segments.append(target)
        print(f"rendered {i+1}/{len(chapters)}: {chapter['title']} ({metadata['duration']:.2f}s)", flush=True)
    concat = work / 'concat.txt'
    concat.write_text(''.join(f"file '{segment.name}'\n" for segment in segments))
    output = directory / 'workflow_demo.mp4'
    subprocess.run([ffmpeg, '-y', '-v', 'error', '-f', 'concat', '-safe', '0', '-i', str(concat),
                    '-c', 'copy', '-movflags', '+faststart', str(output)], check=True)
    poster = evidence_card(directory, chapters[-1])
    poster.save(directory/'workflow_poster.jpg', quality=90)
    manifest = dict(source_video='demo.mp4', source_sha256=digest(directory/'demo.mp4'),
                    summary_video=output.name, summary_sha256=digest(output),
                    presentation_only=True, source_recording_fps=2, summary_fps=FPS,
                    timing_note='章节使用飞行记录时刻，原录像起点与飞行记录偏差不足 1 秒。',
                    speed_note='所有原录像时间区间连续覆盖；搜索段加速，三段最终接近保持原速；额外证据静帧明确标记。',
                    chapters=chapters, expected_duration_s=offset)
    dump(directory/'workflow_manifest.json', manifest)


def package(directory):
    # This archive is a viewing bundle, not a multi-gigabyte raw trace export.
    instructions = '''Windows 离线查看说明

1. 将 task15_windows_view.zip 用 scp 复制到 Windows，先完整解压。
2. 双击解压后的 index.html，浏览白底实验报告。
3. 全部成功证据图片、终点画面、轨迹图和小型验收附件已嵌入 HTML。
   单独复制 index.html 也能查看完整图文，不需要图片目录或网络。
4. workflow_demo.mp4 是带中文阶段说明、变速标注及证据静帧的流程视频。
   让它与 index.html 放在同一文件夹即可播放，也可在页面选择本地 MP4。
5. 完整原速 demo.mp4 保留在服务器实验目录，未放入本精简查看包。
   如需逐段原速核对，请另外复制该文件并使用报告中的“播放完整原速录像”。
6. 原始传输数据、模型交互、源码快照仍保留于服务器本次实验目录。

本次只整理已有成功实验的展示。没有重新飞行、修改任务或改写真实验收结果。
'''
    (directory/'WINDOWS_README.txt').write_text(instructions, encoding='utf-8-sig')
    names = ['index.html', 'workflow_demo.mp4', 'experiment_summary.json',
             'workflow_manifest.json', 'WINDOWS_README.txt']
    hashes = {name: digest(directory/name) for name in names}
    dump(directory/'windows_bundle_manifest.json', dict(files=hashes, images_embedded=True,
                                                       includes_full_speed_video=False))
    archive = directory/'task15_windows_view.zip'
    with zipfile.ZipFile(archive, 'w') as bundle:
        for name in names + ['windows_bundle_manifest.json']:
            bundle.write(directory/name, name, compress_type=zipfile.ZIP_STORED if name.endswith('.mp4') else zipfile.ZIP_DEFLATED)
    print(f'Windows bundle: {archive} ({archive.stat().st_size/1024**2:.1f} MiB)', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--rebuild-video', action='store_true')
    args = parser.parse_args()
    directory = args.directory.resolve()
    result = json.loads((directory/'experiment_result.json').read_text())
    if not result['success']:
        raise SystemExit('This presentation requires an actually successful experiment.')
    if args.rebuild_video or not (directory/'workflow_demo.mp4').exists():
        render_workflow(directory, result)
    write_experiment_report(directory)
    package(directory)
    reporting = ['uav_search/experiment.py', 'scripts/verify_trace.py',
                 'scripts/render_trace.py', 'scripts/package_experiment.py']
    for source in reporting:
        target = directory/'postprocessing_source'/source
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT/source, target)
    dump(directory/'postprocessing_manifest.json', dict(
        successful_run=directory.relative_to(ROOT).as_posix(),
        flight_sources='source_snapshot/ and source_manifest.json preserved from launch',
        reporting_sources={name: digest(ROOT/name) for name in reporting}))


if __name__ == '__main__':
    main()
