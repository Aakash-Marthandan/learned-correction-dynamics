"""Recount the paper's reported results from the saved observations in evidence/.

Run from the repository root. Needs only NumPy and SciPy (requirements-recount.txt):
no model inference, GPU or network access.

    python -m reproduce                       # verify every file, then run all families
    python -m reproduce energy arc_boundary   # run selected families
    python -m reproduce --list                # families and the results they cover

Each family writes JSON under outputs/ and stops with an error if any recounted
value differs from the reference values stored with the evidence.
"""
import argparse
import subprocess
import sys
from pathlib import Path

if not __debug__:
    raise SystemExit('Run without python -O; the recount checks use assertions.')

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / 'reproduce'
# name: (paper results covered, [(script, arguments), ...]). Numbering follows the arXiv edition.
FAMILIES = {
    'main_results': (
        'Sections 3-7, Table 1: full-test accuracy and depth curves, trajectories, carry resets, '
        'MLP matched-error repair and communication, the MLP initialization series, restart '
        'pools and released ARC TRM queries',
        [('main_results.py', ())]),
    'extended_controls': (
        'Appendices A.3.1, A.3.2 and A.3.6: released-model comparisons, clue conflicts in '
        'matched-error grids, recipe contrasts and the TRM-cell control',
        [('extended_controls.py', ())]),
    'completion_probes': (
        'Section 3.1, Appendix A.3.1: inner-cycle completion probes',
        [('completion_probes.py', ())]),
    'attention': (
        'Sections 3-6: final-attention repair, communication, resets, initialization, timing '
        'and ranking',
        [('attention.py', ())]),
    'repair_state_controls': (
        'Section 4, Appendices A.3.2-A.3.3: clue-compatible repair and readout-preserving '
        'state controls',
        [('repair_state_controls.py', ())]),
    'structured_replay_controls': (
        'Section 4, Figure 2, Appendices A.3.2-A.3.3: structured corruptions, message replay '
        'and its paired outcomes',
        [('structured_replay_controls.py', ()), ('replay_pairs.py', ('--check',))]),
    'response_transfer': (
        'Section 4.2, Appendices A.7 and A.13, Tables 19, 20 and 30: response '
        'transfer, one-time disruption and the sensitivity checks',
        [('response_transfer.py', ('--check',)), ('transfer_sensitivity.py', ('--check',))]),
    'natural_conflict': (
        'Section 4.2, Appendix A.7.1, Table 21: which cell changes at a natural conflict',
        [('natural_conflict.py', ('--check',))]),
    'messages_and_cooperation': (
        'Sections 4-4.1, Appendices A.9-A.10, Tables 24-26: repair prediction, cooperation '
        '(with the width-128 follow-up), replay, substitution, delay and conflict paths',
        [('messages_and_cooperation.py', ('--check',)), ('cooperation_followup.py', ('--check',))]),
    'training_runs': (
        'Section 3, Appendix A.8, Tables 22-23, Figure 6: three training runs, the two-state '
        'factorial and its depth comparison, and common-grid continuation',
        [('training_runs.py', ('--check',))]),
    'initialization_and_stopping': (
        'Sections 5-6, Appendices A.11-A.12, Tables 27-29: the MLP initialization series, '
        'Gaussian-start robustness, state swaps, first-valid stopping across three runs and timing',
        [('initialization_and_stopping.py', ('--check',)), ('initialization_series.py', ('--check',)),
         ('first_valid_caps.py', ('--check',))]),
    'restart_selection': (
        'Section 6, Appendix A.3.5: the nested TRM restart bank, the paired 8-to-128 comparison, '
        'tie bounds, the exact subset expectation and the plurality bound',
        [('restart_selection.py', ('--check',))]),
    'energy': (
        'Appendix A.6: exploratory potentials and the update test',
        [('energy.py', ('--check',))]),
    'arc_boundary': (
        'Section 7, Figure 5, Appendix A.4: released ARC TRM demonstrations, queries and '
        'candidate pools; ConceptARC retention',
        [('arc_boundary.py', ()), ('arc_queries.py', ('--check',))]),
    'arc_followups': (
        'Section 7, Appendix A.4: ARC depth and restarts; qualified FPRM analyses',
        [('arc_followups.py', ())]),
}


def run(command):
    print('\n$ ' + ' '.join(command), flush=True)
    subprocess.run([sys.executable, *command], cwd=ROOT, check=True)


def main():
    ap = argparse.ArgumentParser(prog='python -m reproduce', description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('families', nargs='*', metavar='family', help='families to run (default: all)')
    ap.add_argument('--list', action='store_true', help='list the families and exit')
    ap.add_argument('--skip-verify', action='store_true', help='skip the manifest check')
    args = ap.parse_args()
    if args.list:
        for name, (covers, _) in FAMILIES.items():
            print(f'{name:28s} {covers}')
        return
    unknown = sorted(set(args.families) - set(FAMILIES))
    if unknown:
        ap.error('unknown family: ' + ', '.join(unknown) + ' (see --list)')
    if not args.skip_verify:
        run(['scripts/verify_release.py'])
    for name in args.families or FAMILIES:
        for script, extra in FAMILIES[name][1]:
            command = ['reproduce/' + script, *extra]
            if '--check' in extra:
                command += ['--output', f"outputs/{script.removesuffix('.py')}.json"]
            run(command)
    print('\nPASS: all requested recounts match the saved reference values.', flush=True)


if __name__ == '__main__':
    main()
