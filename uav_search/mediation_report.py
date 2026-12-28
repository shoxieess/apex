"""Render a standalone Chinese handoff report using the exact recorded PNGs."""

import argparse
import base64
import csv
from pathlib import Path

import torch

from uav_search.grpo_stage6 import read


def png(frame):
    return 'data:image/png;base64,' + base64.b64encode(frame.png).decode('ascii')


def case(root, name):
    folder = root / name
    log = read(folder / 'flight.json')
    saved = torch.load(folder / 'views.pt', weights_only=False)
    labels = {'inward': '向内搜索', 'outward': '向外搜索', 'hidden': '撤掉线索', 'rescue': '换回线索'}
    moves = ['直行', '左转', '右转', '掉头']
    s, r = log['layout']['sender'], log['layout']['receiver']
    html = f'<section><h2>{name}　·　{s} 提供线索，{r} 决策</h2><p>切换地图干预，查看相同起点下的仿真原始画面与策略输出。黄色条表示实际选择。</p>'
    for i, (key, title) in enumerate(labels.items()):
        html += f'<input type="radio" name="{name}" id="{name}{i}" {"checked" if not i else ""}><label for="{name}{i}">{title}</label>'
        choice = log['plan']['choices'][key]
        event = log['live'][key]
        turn = moves[choice['action']]
        outcome = '定位成功' if event['success'] else ('未检出' if not event['hit'] else '误定位')
        detail = f'　误差 {event["error_m"]:.2f} 米' if event['hit'] else ''
        src = 'inward' if key == 'rescue' else key
        if key == 'hidden':
            picture = '<div class="empty">本次不传入新增的语义层</div>'
            caption = '保留两机初始观测'
        else:
            picture = f'<img src="{png(saved["sources"][src]["frame"])}" alt="建图来源视图">'
            record = log['sources'][src]
            caption = f'{s} {moves[record["action"]]}后的视图　·　{record["commit"]["voxels"]} 个体素'
            if key == 'rescue':
                caption = '将向外分支的语义层替换为向内观测'
        bars = ''
        for j, p in enumerate(choice['p']):
            bars += f'<div class="bar {"chosen" if j == choice["action"] else ""}"><span>{moves[j]}</span><div><i style="width:{100 * p:.4f}%"></i></div><b>{p:.1%}</b></div>'
        html += f'''<article class="panel p{i}"><figure>{picture}<figcaption>{caption}</figcaption></figure>
        <div class="response"><small>队友 {r} 的动作概率</small>{bars}<strong>{turn}　→　{outcome}</strong>{detail}</div>
        <figure><img src="{png(saved['live'][key])}" alt="队友动作后视图"><figcaption>{r} {turn}后的独立采图</figcaption></figure></article>'''
    return html + '</section>'


def render(root):
    summary = read(root / 'audit.json')
    rows = list(csv.DictReader((root / 'layouts.csv').open()))
    effect = summary['effect']
    html = """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>APEX 双机地图干预实验</title><style>
*{box-sizing:border-box}body{font:16px/1.6 "Noto Sans CJK SC","Microsoft Yahei",sans-serif;color:#172d38;background:#f1f5f4;margin:0}
main{max-width:1150px;margin:38px auto;padding:0 16px}section{background:white;padding:26px;margin-top:24px;border-radius:14px}
h1,h2{margin:6px 0}h1{font-size:clamp(26px,4vw,40px)}h2{font-size:21px}p,small,figcaption{color:#486472}p{margin:6px 0 19px}
small{letter-spacing:.09em;font-weight:bold}input{position:absolute;opacity:0}label{display:inline-block;border:1px solid #bdd0d1;padding:6px 14px;border-radius:7px;margin:0 6px 6px 0;cursor:pointer}
input:checked+label{background:#074a51;color:white}input:focus-visible+label{outline:3px solid #e79511}
.panel{display:none;align-items:center;gap:24px;grid-template-columns:1fr 1fr 1fr;margin-top:14px}
input:checked+label+.panel{display:grid}
section:has(.panel){display:flex;flex-wrap:wrap}section h2,section p,.panel{width:100%}.panel{order:8}
figure{margin:0}img,.empty{display:block;width:100%;border-radius:8px;aspect-ratio:1}.empty{background:#e7eeef;display:grid;place-items:center;color:#395e68}
figcaption{font-size:14px;margin-top:6px}.bar{display:grid;grid-template-columns:42px 1fr 58px;gap:4px;margin:12px 0;align-items:center}
.bar div{background:#edf2f3}.bar i{display:block;background:#519a99;height:12px}.chosen i{background:#efa813}.bar b{text-align:right;font-variant-numeric:tabular-nums}
strong{display:block;margin-top:24px;font-size:20px;color:#074a51}.metrics{display:flex;gap:12px;flex-wrap:wrap}.metrics div{flex:1 1 160px;padding:16px;background:#103e48;color:white;border-radius:10px}
.metrics b{font-size:30px;display:block;color:#95e4d5}.table{overflow:auto}table{width:100%;text-align:left;border-collapse:collapse;white-space:nowrap;font-size:14px}
td,th{padding:7px 12px;border-bottom:1px solid #dbe4e6}tr.pass{background:#e6f8f1}summary{cursor:pointer;font-weight:bold}
@media(max-width:790px){.panel{grid-template-columns:1fr}section{padding:16px}label{font-size:13px;padding:6px}figure{max-width:460px}}
</style><main><small>APEX　 /　 CABINLAKE　 /　 STAGE 08</small><h1>一条地图线索怎样改变队友的定位结果</h1>"""
    html += f"""<p>同一目标，24 个留出布局，5 个冻结策略。只交接提供方新增的共享地图语义层，接收方重新决策并实飞。</p>
<div class="metrics"><div>平均成功概率差<b>+{100 * effect['mean']:.2f} 个百分点</b></div><div>实飞改选动作<b>{summary['live_flip']} / 24</b></div>
<div>严格复现<b>{summary['strict']} / 24</b></div><div>同时无提前检出<b>{summary['strict_without_early_hit']} / 24</b></div></div>"""
    html += case(root, 'test-01')
    html += f"""<section><h2>如何理解这组结果</h2><p>向内地图与向外地图下，按四个动作的实飞结果和策略概率计算，平均成功概率分别为 {summary['inward_value']:.2%} 和 {summary['outward_value']:.2%}。以布局为单位分层重采样，配对差的 95% 区间为 {effect['low'] * 100:.2f} 至 {effect['high'] * 100:.2f} 个百分点。新采图复飞的差为 {summary['repeat_effect']['mean'] * 100:.2f} 个百分点。</p>
<p>严格复现要求向内与换回地图均成功，向外与撤掉地图均失败，队友改选动作，两轮穷举实飞均支持上述成败方向。原任务可能由提供方提前终止，受控实验指定队友做最终定位。结论限于此任务和交接条件。</p>
<details open><summary>全部 24 个留出布局</summary><div class="table"><table><tr><th>布局</th><th>提供方</th><th>向内</th><th>向外</th><th>撤掉</th><th>换回</th><th>配对差</th><th>严格复现</th><th>无提前检出</th></tr>"""
    for r in rows:
        ok = r['strict'] == 'True'
        clean = r['no_provider_hit'] == r['no_initial_hit'] == 'True'
        cells = ''.join(
            '<td>' + ('成功' if r['live_' + k] == 'True' else '失败') + '</td>'
            for k in ('inward', 'outward', 'hidden', 'rescue')
        )
        html += f"""<tr class="{'pass' if ok else ''}"><td>{r['layout']}</td><td>{r['sender']}</td>{cells}<td>{float(r['effect']) * 100:+.1f} 个百分点</td><td>{'是' if ok else '否'}</td><td>{'是' if clean else '否'}</td></tr>"""
    html += '</table></div></details><p>四个成败列来自轮换分配的一个冻结策略的实际飞行。配对差按该布局的五个策略平均。</p></section>'
    if (root / 'repeat_audit.json').exists():
        extra = read(root / 'repeat_audit.json')
        html += f"""<section><h2>补充验证　·　提供方移远后重新建图</h2><p>另取 10 个布局，每个分别启动两次仿真。严格复现且没有提前检出的布局数，首轮为 {extra['counts'][0]['confirmed']}，次轮为 {extra['counts'][1]['confirmed']}，两轮同时满足的有 {len(extra['both']['confirmed'])} 个。补充结果单独统计。</p></section>"""
    if (root / 'cold_audit.json').exists():
        cold = read(root / 'cold_audit.json')
        html += f"""<section><h2>原案例复查　·　重新启动仿真并建图</h2><p>固定 test-01 的布局和策略，5 次独立启动中有 {cold['strict']} 次复现严格链条，其中 {cold['confirmed']} 次没有提前检出。这些复查只反映这一案例的重复性。</p></section>"""
    (root / 'report.html').write_text(html + '</main></html>', encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    render(parser.parse_args().root)
