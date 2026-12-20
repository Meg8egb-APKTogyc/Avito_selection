from __future__ import annotations

from typing import Iterable, Sequence

VERTICALS = ("Goods", "Transport", "Realty", "Services")


def f1_binary(preds: Sequence[str], targets: Sequence[str]) -> float:
    p_count = 0
    t_count = 0
    c_count = 0
    for pred, target in zip(preds, targets):
        pred_has = pred != "NONE"
        target_has = target != "NONE"
        if pred_has:
            p_count += 1
        if target_has:
            t_count += 1
        if pred_has and target_has and pred == target:
            c_count += 1
    if p_count + t_count == 0:
        return 0.0
    return 2.0 * c_count / (p_count + t_count)


def print_report(
    verticals: Iterable[str],
    preds: Sequence[str],
    targets: Sequence[str],
) -> float:
    buckets = {v: ([], []) for v in VERTICALS}
    for vertical, pred, target in zip(verticals, preds, targets):
        buckets.setdefault(vertical, ([], []))[0].append(pred)
        buckets.setdefault(vertical, ([], []))[1].append(target)
    scores = {v: f1_binary(p, t) for v, (p, t) in buckets.items() if p}
    for v in VERTICALS:
        if v in scores:
            print(f"  {v:10s}: F1 = {scores[v]:.4f}")
    macro = sum(scores.values()) / len(scores) if scores else 0.0
    print(f"  {'MACRO':10s}: F1 = {macro:.4f}")
    return macro
