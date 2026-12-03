#!/usr/bin/env python3
"""Evaluate a Sudoku-Extreme checkpoint: fixed-start depth, restart banks and per-step records.

Thin command-line entry point for recursive_reasoning.evaluation; run with --help for options.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from recursive_reasoning.evaluation import main

if __name__ == '__main__':
    main()
