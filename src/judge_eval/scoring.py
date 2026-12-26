"""Fit calibration on the training instances and score every method on the held-out ones."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from .calibrate import (
    IsotonicRegressor,
    TemperatureScaler,
    logit,
    select_variant,
    sigmoid,
    split_instances,
)
from .models import Judgment
from .stats import (
    bootstrap_difference,
    bootstrap_metrics,
    calibration_curve,
    confidence_curve,
    correctness,
)

BASELINE = "plain"


@dataclass
class Table:
    """The judgments of one mode and one prompt as aligned arrays."""

    instance_ids: np.ndarray
    truths: np.ndarray
    stated: np.ndarray
    token_logits: np.ndarray | None
    train: np.ndarray
    unreadable: int
    no_confidence: int

    @classmethod
    def build(cls, js: list[Judgment], train_ids: set[str]) -> Table:
        stated = np.array([j.stated_score for j in js])
        logits = None
        if any(j.logit is not None for j in js):
            # A few replies may lack a usable token; the stated confidence stands in there.
            fallback = logit(stated)
            logits = np.array(
                [f if j.logit is None else j.logit for j, f in zip(js, fallback, strict=True)]
            )
        return cls(
            instance_ids=np.array([j.instance_id for j in js]),
            truths=np.array([j.truth for j in js], dtype=bool),
            stated=stated,
            token_logits=logits,
            train=np.array([j.instance_id in train_ids for j in js], dtype=bool),
            unreadable=sum(j.verdict is None for j in js),
            no_confidence=sum(j.verdict is not None and j.confidence is None for j in js),
        )


def _methods(prompt: str, t: Table) -> list[dict[str, Any]]:
    """Every scoring method for one prompt, as probabilities for all rows.

    Fitting reads only ``t.train`` rows. Calibration uses token probabilities when the
    endpoint returned them and the stated confidence otherwise.
    """
    out = [{"prompt": prompt, "confidence": "stated", "calibration": "none", "p": t.stated}]
    source, logits = "stated", logit(t.stated)
    if t.token_logits is not None:
        source, logits = "token", t.token_logits
        out.append(
            {"prompt": prompt, "confidence": "token", "calibration": "none", "p": sigmoid(logits)}
        )
    scaler = TemperatureScaler().fit(logits[t.train], t.truths[t.train])
    raw = sigmoid(logits)
    isotonic = IsotonicRegressor().fit(raw[t.train], t.truths[t.train])
    common = {"prompt": prompt, "confidence": source}
    out.append(
        common
        | {
            "calibration": "temperature",
            "p": scaler.predict(logits),
            "temperature": scaler.temperature,
        }
    )
    out.append(common | {"calibration": "isotonic", "p": isotonic.predict(raw)})
    return out


def _score_mode(
    mode: str, by_variant: dict[str, list[Judgment]], train_ids: set[str], n_boot: int, seed: int
) -> dict[str, Any]:
    pairwise = mode == "pairwise"
    # Compare prompts on the same rows, whatever an interrupted run left behind.
    shared = set.intersection(*({j.key[2:] for j in js} for js in by_variant.values()))
    tables: dict[str, Table] = {}
    for variant, js in sorted(by_variant.items()):
        rows = sorted(
            (j for j in js if j.key[2:] in shared), key=lambda j: (j.run_id, j.pair_id or "")
        )
        tables[variant] = Table.build(rows, train_ids)
    base = BASELINE if BASELINE in tables else sorted(tables)[0]
    ref = tables[base]
    held = ~ref.train

    def summary(ids: np.ndarray, p: np.ndarray, truths: np.ndarray) -> dict[str, Any]:
        ivs = bootstrap_metrics(ids, p, truths, pairwise, n_boot, seed)
        return {k: v.to_dict() for k, v in ivs.items()}

    out: dict[str, Any] = {
        "rows": len(ref.truths),
        "instances": len(set(ref.instance_ids)),
        "dropped_rows": sum(len(js) for js in by_variant.values()) - len(shared) * len(tables),
        "true_share": float(ref.truths.mean()) if len(ref.truths) else None,
        "baseline_prompt": base,
        "prompts": {
            v: {
                "unreadable": t.unreadable,
                "no_confidence": t.no_confidence,
                "said_true_share": float((t.stated > 0.5).mean()),
                "metrics": summary(t.instance_ids, t.stated, t.truths),
            }
            for v, t in tables.items()
        },
    }
    out["train_rows"], out["heldout_rows"] = int(ref.train.sum()), int(held.sum())
    out["heldout_instances"] = len(set(ref.instance_ids[held]))
    if not ref.train.any() or not held.any():
        out["heldout"] = []
        return out

    agreement = {
        v: float(correctness(t.stated[t.train], t.truths[t.train]).mean())
        for v, t in tables.items()
    }
    chosen = select_variant(agreement, baseline=base)
    out["prompt_selection"] = {"train_accuracy": agreement, "chosen": chosen}

    methods = _methods(base, ref)
    if chosen != base:
        methods += _methods(chosen, tables[chosen])
    ids, truths = ref.instance_ids[held], ref.truths[held]
    baseline_p = methods[0]["p"][held]
    rows: list[dict[str, Any]] = []
    for i, m in enumerate(methods):
        p = m.pop("p")[held]
        row = m | {
            "metrics": summary(ids, p, truths),
            "confidence_curve": [asdict(b) for b in confidence_curve(p, truths)],
            "probability_curve": [asdict(b) for b in calibration_curve(p, truths)],
        }
        if i:
            diff = bootstrap_difference(ids, baseline_p, p, truths, pairwise, n_boot, seed)
            row["change"] = {k: v.to_dict() for k, v in diff.items()}
        rows.append(row)
    out["heldout"] = rows
    return out


def score(judgments: list[Judgment], n_boot: int = 1000, seed: int = 0) -> dict[str, Any]:
    """The content of ``metrics.json``: per mode, every prompt and every held-out method."""
    judges = sorted({j.judge for j in judgments})
    if len(judges) != 1:
        raise ValueError(f"score one judge at a time, got {judges}")
    train_ids, heldout_ids = split_instances({j.instance_id for j in judgments}, seed=seed)
    grouped: dict[str, dict[str, list[Judgment]]] = {}
    for j in judgments:
        grouped.setdefault(j.mode, {}).setdefault(j.variant, []).append(j)
    return {
        "judge": judges[0],
        "bootstrap": n_boot,
        "split": {"seed": seed, "train": len(train_ids), "heldout": len(heldout_ids)},
        "modes": {
            m: _score_mode(m, v, train_ids, n_boot, seed) for m, v in sorted(grouped.items())
        },
    }
