#!/usr/bin/env python3
"""Recount the final-attention diagnostics (Sections 3-6) from saved observations.

This checks the decoded records distributed in evidence/attention (NumPy only).
The full-logit analyzers (--full) need the saved logits, which are in the full
archive (python scripts/download_artifacts.py full-archive). Run that archive's
own tools/reproduce_attention.py there; see docs/REPRODUCTION.md.
"""
import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--full', action='store_true',
                    help='run the full-logit analyzers (requires the full evidence archive)')
    args = ap.parse_args()
    if args.full:
        import numpy as np
        chunk = next((HERE.parent / "evidence/attention/attention_128").rglob("*.npz"))
        with np.load(chunk, allow_pickle=False) as z:
            if "logits" not in z.files:
                raise SystemExit("The saved logits are not in this repository's evidence. Use the full archive: "
                                 "python scripts/download_artifacts.py full-archive, then run "
                                 "tools/reproduce_attention.py inside full_archive/ (docs/REPRODUCTION.md).")
    scripts = (('attention_full.py', 'attention_full_followup.py', 'attention_timing_ranking.py')
               if args.full else ('attention_compact.py',))
    for script in scripts:
        subprocess.run([sys.executable, str(HERE / script)], check=True)
    print('All attention findings match the original scientific records.')


if __name__ == '__main__':
    main()
