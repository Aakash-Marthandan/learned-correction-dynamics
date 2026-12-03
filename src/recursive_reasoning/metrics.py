"""Finite, representation-independent observables used in the paper.

Trajectory arrays have shape (steps, cases); candidate arrays have shape
(cases, starts). No observable here certifies a latent fixed point.
"""
import numpy as np


def trajectory_events(exact):
    exact = np.asarray(exact, dtype=bool)
    if exact.ndim != 2 or min(exact.shape) == 0:
        raise ValueError('Expected a nonempty (steps, cases) array')
    ever = exact.any(axis=0)
    first = np.where(ever, exact.argmax(axis=0) + 1, 0)
    any_loss = (exact[:-1] & ~exact[1:]).any(axis=0)
    return dict(first_step=first, ever=ever, final=exact[-1],
                any_loss=any_loss, terminal_loss=ever & ~exact[-1],
                gained=~exact[0] & exact[-1], lost=exact[0] & ~exact[-1],
                retained_every_step=exact.all(axis=0))


def trajectory_counts(exact):
    events = trajectory_events(exact)
    return {'n': int(exact.shape[1]), 'steps': int(exact.shape[0]),
            'correct_by_step': np.asarray(exact, dtype=bool).sum(axis=1).tolist(),
            **{k: int(v.sum()) for k, v in events.items() if k != 'first_step'},
            'first_hit_histogram': np.bincount(events['first_step'], minlength=len(exact)+1).tolist()}


def candidate_prefixes(exact, scores, prefixes=(1, 2, 4, 8, 16, 32, 64, 128)):
    exact, scores = np.asarray(exact, dtype=bool), np.asarray(scores)
    if exact.ndim != 2 or exact.shape != scores.shape or not exact.size:
        raise ValueError('Exactness and scores must have the same nonempty shape')
    if not np.isfinite(scores).all():
        raise ValueError('Selection scores must be finite')
    out = {}
    for k in prefixes:
        if k < 1:
            raise ValueError('Prefixes must be positive')
        if k > exact.shape[1]:
            continue
        choices = scores[:, :k].argmin(axis=1)  # earliest stored draw on ties
        selected = exact[np.arange(len(exact)), choices]
        covered = exact[:, :k].any(axis=1)
        out[str(k)] = dict(n=len(exact), covered=int(covered.sum()),
                          selected=int(selected.sum()),
                          uncovered=int((~covered).sum()),
                          misselected=int((covered & ~selected).sum()))
    return out


def paired_outcomes(before, after):
    before, after = np.asarray(before, bool), np.asarray(after, bool)
    if before.ndim != 1 or before.shape != after.shape or not before.size:
        raise ValueError('Expected aligned nonempty per-case outcomes')
    return dict(n=len(before), before=int(before.sum()), after=int(after.sum()),
                gained=int((~before & after).sum()), lost=int((before & ~after).sum()),
                changed=int((before != after).sum()),
                difference_pp=float(100 * (after.mean() - before.mean())))
