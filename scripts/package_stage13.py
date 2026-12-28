"""Pack the Stage 13 project overlay and compact replay data, never credentials or simulator binaries."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

PROJECT = Path(__file__).resolve().parents[1]
BASE = PROJECT / 'outputs/grpo_stage13'


def files():
    for pattern in [
        'uav_search/*stage13*.py',
        'tests/test_stage13.py',
        'configs/grpo_stage13*.json',
        'docs/grpo-stage13*.md',
        'docs/jev-analysis/receiver-grpo.md',
        'scripts/package_stage13.py',
    ]:
        yield from PROJECT.glob(pattern)
    yield BASE / 'geometry.json'
    yield BASE / 'pytest.log'
    yield from BASE.glob('views/*/*/views.json')
    for stage in ('final', 'response'):
        folder = BASE / stage
        for required in [
            'replay.json',
            'checks.json',
            'results.json',
            'exposure-audit.json',
            'mining.json',
            'live/verification.json',
        ]:
            if not (folder / required).is_file():
                raise FileNotFoundError(folder / required)
        for pattern in [
            '*.json',
            '*.csv',
            'views/*/*/views.json',
            'blind-audit/*.json',
            'blind-audit/*.csv',
            '13*/actor.pt',
            '13*/training.json',
            '13*/decisions.csv',
            '13*/window*/*.npz',
            '13*/window*/*.json',
            '13*/window*/credit.json.gz',
            'live*/flights.json',
            'live*/schedule.json',
            'live*/results.csv',
            'live*/verification.json',
            'live*/target*/survey.json',
            'live*/target*/h?/flight.json',
        ]:
            yield from folder.glob(pattern)
        # Include the frames referenced in the report, not all the depth tensors.
        yield from folder.glob('live/target*/h0/step2-A.png')
        yield from folder.glob('live/target*/h?/step0-B.png') if stage == 'response' else []
    for name in ('0-B.png', '1-C.png', '2-A.png'):
        yield BASE / 'views/train04/2' / name


def bundle(target):
    fileset = sorted(set(files()))
    tmp = target.with_suffix('.tmp')
    signatures = {}
    with ZipFile(tmp, 'w', compression=ZIP_DEFLATED, compresslevel=5) as z:
        for f in fileset:
            name = f.relative_to(PROJECT).as_posix()
            if f.is_symlink() or not f.resolve().is_relative_to(PROJECT):
                raise ValueError(f'Unexpected file {name}')
            data = f.read_bytes()
            signatures[name] = hashlib.sha256(data).hexdigest()
            z.writestr(name, data)
        z.writestr('stage13-sha256.json', json.dumps(signatures, sort_keys=True, indent=2))
    with ZipFile(tmp) as z:
        for name, sha in signatures.items():
            if hashlib.sha256(z.read(name)).hexdigest() != sha:
                raise ValueError(f'Bad archive {name}')
    tmp.replace(target)
    print(len(fileset), 'files', target.stat().st_size, 'bytes')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=BASE / 'stage13-replay.zip')
    bundle(parser.parse_args().output)
