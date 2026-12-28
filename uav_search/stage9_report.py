"""Build the local experiment report, retaining unmodified simulator PNGs."""

import argparse
import csv
import json
from pathlib import Path

import torch

from uav_search.grpo_stage6 import read


def render(root):
    replay = read(root / 'replay.json')
    summary = read(root / 'summary.json')
    with (root / 'ranking.csv').open() as file:
        rows = list(csv.DictReader(file))
    for name in replay:
        folder = root / name
        frames = torch.load(folder / 'frames.pt', weights_only=False)
        for key, frame in frames.items():
            if key == 'base':
                for n, f in frame.items():
                    (folder / f'{n}.png').write_bytes(f.png)
            else:
                (folder / f'{key}.png').write_bytes(frame.png)
    page = Path(__file__).with_name('stage9_report.html').read_text()
    payload = json.dumps(dict(summary=summary, replay=replay, rows=rows), ensure_ascii=False, allow_nan=False)
    (root / 'report.html').write_text(page.replace('STAGE_NINE_DATA', payload.replace('<', r'\u003c')))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    render(parser.parse_args().root)
