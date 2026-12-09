"""Agreement statistics between judge labels and golden labels, with seeded bootstrap CIs."""

import math
from collections import Counter
from collections.abc import Sequence
from typing import Any

from ...statistics.bootstrap import BOOTSTRAP_RESAMPLES as BOOTSTRAP_RESAMPLES
from ...statistics.bootstrap import BOOTSTRAP_SEED as BOOTSTRAP_SEED
from ...statistics.bootstrap import bootstrap_ci as bootstrap_ci

ABSTAIN = "unsure"


def _div(a: float, b: float) -> float | None:
    return a / b if b else None


def kappa(pairs: Sequence[tuple[str, str]]) -> float | None:
    """Cohen's kappa over ``(truth, prediction)`` pairs; ``None`` when undefined."""
    n = len(pairs)
    if n == 0:
        return None
    observed = sum(1 for t, p in pairs if t == p) / n
    truth, pred = Counter(t for t, _ in pairs), Counter(p for _, p in pairs)
    expected = sum(truth[c] * pred[c] for c in truth.keys() | pred.keys()) / (n * n)
    if math.isclose(expected, 1.0):
        return 1.0 if math.isclose(observed, 1.0) else None
    return (observed - expected) / (1 - expected)


def binary_stats(pairs: Sequence[tuple[str, str]], positive: str) -> dict[str, float | None]:
    """``pairs`` exclude abstentions. Positive = the label that lets the test pass."""
    tp = sum(1 for t, p in pairs if t == positive and p == positive)
    fn = sum(1 for t, p in pairs if t == positive and p != positive)
    tn = sum(1 for t, p in pairs if t != positive and p != positive)
    fp = sum(1 for t, p in pairs if t != positive and p == positive)
    return {
        "tpr": _div(tp, tp + fn), "tnr": _div(tn, tn + fp), "precision": _div(tp, tp + fp),
        "accuracy": _div(tp + tn, len(pairs)), "kappa": kappa(pairs),
    }  # fmt: skip


def multiclass_stats(pairs: Sequence[tuple[str, str]]) -> dict[str, Any]:
    classes = sorted({t for t, _ in pairs})
    per: dict[str, dict[str, float | None]] = {}
    for c in classes:
        tp = sum(1 for t, p in pairs if t == c and p == c)
        fn = sum(1 for t, p in pairs if t == c and p != c)
        fp = sum(1 for t, p in pairs if t != c and p == c)
        prec, rec = _div(tp, tp + fp), _div(tp, tp + fn)
        f1 = _div(2 * tp, 2 * tp + fp + fn) if tp + fn else None  # no true positives: 0.0
        per[c] = {"precision": prec, "recall": rec, "f1": f1, "support": float(tp + fn)}
    f1s = [v["f1"] for v in per.values() if v["f1"] is not None]
    return {"per_class": per, "macro_f1": sum(f1s) / len(f1s) if f1s else None,
            "accuracy": _div(sum(1 for t, p in pairs if t == p), len(pairs)),
            "kappa": kappa(pairs)}  # fmt: skip


def split_abstentions(
    rows: Sequence[tuple[str, str]],
) -> tuple[list[tuple[str, str]], float | None]:
    """``(decided pairs, abstain rate)``; an abstention is a prediction of ``unsure``."""
    decided = [(t, p) for t, p in rows if p != ABSTAIN]
    return decided, _div(len(rows) - len(decided), len(rows))
