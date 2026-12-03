#!/usr/bin/env python3
"""Rebuild the three files that the full-archive release asset withholds, byte for byte.

The Sudoku-Extreme dataset declares no license, so the full archive omits its three files that
hold the complete test split: two prepared datasets and a copy of the split questions. This script
rebuilds them from the public CSVs (https://huggingface.co/datasets/sapientinc/sudoku-extreme)
with the repository's data scripts, run with the relative paths that each original file records
in its `meta` field. It checks every file against full_archive/WITHHELD.json and copies it into
the archive. Afterwards the archive's own tools, including tools/verify_release.py and the
full-logit analyzers, run unchanged. Needs only NumPy (requirements-recount.txt); about a minute.

    python scripts/download_artifacts.py full-archive
    python scripts/restore_withheld.py --train-csv PATH/train.csv --test-csv PATH/test.csv

Byte identity was verified with NumPy 2.5.1 and the standard zlib library. If a different
compression library changes the bytes while every array still matches, the file is restored
with a warning, and the archive's own file-hash checks will report it as changed.
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PREP = 'data/sudoku_extreme'  # the layout recorded in the original files' meta fields
MON = 'evidence/attention/source_data/sudoku_extreme_seed0_mon512.npz'
VAL = 'evidence/attention/source_data/sudoku_extreme_seed0_val10k.npz'
SPLIT = 'evidence/hardening/split_questions.npz'


def sha(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def arrays_match(path, expected):
    with np.load(path, allow_pickle=False) as z:
        return all(hashlib.sha256(np.ascontiguousarray(z[k]).tobytes()).hexdigest() == h
                   for k, h in expected.items())


def link(src, dst):
    try:
        os.symlink(src, dst)
    except OSError:
        shutil.copyfile(src, dst)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--train-csv', type=Path, required=True, help="Sudoku-Extreme's train.csv")
    ap.add_argument('--test-csv', type=Path, required=True, help="Sudoku-Extreme's test.csv")
    ap.add_argument('--archive', type=Path, default=ROOT / 'full_archive',
                    help='the extracted full archive (default: full_archive/)')
    a = ap.parse_args()
    record = json.loads((a.archive / 'WITHHELD.json').read_text())['files']
    assert set(record) == {MON, VAL, SPLIT}, sorted(record)
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        (work / PREP).mkdir(parents=True)
        link(a.train_csv.resolve(), work / PREP / 'train.csv')
        link(a.test_csv.resolve(), work / PREP / 'test.csv')

        def run(script, *args):
            subprocess.run([sys.executable, str(ROOT / 'scripts' / script), *args], cwd=work, check=True,
                           stdout=subprocess.DEVNULL)

        run('prepare_data.py', '--train', f'{PREP}/train.csv', '--test', f'{PREP}/test.csv', '--seed', '0',
            '--k', '1000', '--n-val', '64', '--out', f'{PREP}/sudoku_extreme_seed0.npz')
        run('make_monitor_set.py', '--npz', f'{PREP}/sudoku_extreme_seed0.npz', '--train-csv',
            f'{PREP}/train.csv', '--out', f'{PREP}/sudoku_extreme_seed0_mon512.npz')
        run('make_validation_pool.py', '--npz', f'{PREP}/sudoku_extreme_seed0_mon512.npz', '--train-csv',
            f'{PREP}/train.csv', '--out', f'{PREP}/sudoku_extreme_seed0_val10k.npz')
        with np.load(work / PREP / 'sudoku_extreme_seed0_mon512.npz', allow_pickle=False) as z:
            np.savez_compressed(work / 'split_questions.npz', train_q=z['train_q'], val_q=z['val_q'],
                                test_q=z['test_q'])
        built = {MON: work / PREP / 'sudoku_extreme_seed0_mon512.npz',
                 VAL: work / PREP / 'sudoku_extreme_seed0_val10k.npz',
                 SPLIT: work / 'split_questions.npz'}
        exact = {name: sha(path) == record[name]['sha256'] for name, path in built.items()}
        for name, path in built.items():
            if not exact[name] and not arrays_match(path, record[name]['array_sha256']):
                raise SystemExit(f'{name}: the rebuilt arrays differ from WITHHELD.json; check the CSVs')
        for name, path in built.items():
            dst = a.archive / name
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, dst)
            note = 'byte for byte' if exact[name] else 'arrays identical, bytes differ (see the module notes)'
            print(f'restored {name}: {note}')
    if all(exact.values()):
        print('PASS: the three withheld files are restored byte for byte')
    else:
        print('WARNING: some files match only array for array; the archive\'s file-hash checks will flag them')


if __name__ == '__main__':
    main()
