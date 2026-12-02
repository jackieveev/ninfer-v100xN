#!/usr/bin/env python3
"""Compare two ninfer_v100_logit_drift probe outputs captured from the same corpus.

For every probed position this reports full-vocabulary KL(reference || test), top-1 agreement
and the teacher-forced negative log-likelihood of the saved corpus token under each run.
An optional control run of the reference build under another configuration is reported against
the same reference. A bit-exact change must also leave the .bin files byte-identical.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def load(prefix: str) -> tuple[dict, np.ndarray]:
    meta = json.loads(Path(prefix + ".json").read_text())
    raw = np.fromfile(prefix + ".bin", dtype=np.uint16)
    rows = len(meta["positions"])
    if raw.size != rows * meta["vocabulary"]:
        raise ValueError(f"{prefix}.bin does not hold {rows} rows of {meta['vocabulary']} logits")
    logits = (raw.astype(np.uint32) << 16).view(np.float32).reshape(rows, meta["vocabulary"])
    return meta, logits


def log_softmax(logits: np.ndarray) -> np.ndarray:
    values = logits.astype(np.float64)
    values -= values.max(axis=-1, keepdims=True)
    return values - np.log(np.exp(values).sum(axis=-1, keepdims=True))


def compare(reference: str, test: str) -> dict:
    ref_meta, ref_logits = load(reference)
    test_meta, test_logits = load(test)
    keys = [(p["case"], p["position"], p["target"]) for p in ref_meta["positions"]]
    if keys != [(p["case"], p["position"], p["target"]) for p in test_meta["positions"]]:
        raise ValueError(f"{reference} and {test} were not probed on the same corpus positions")
    targets = np.array([key[2] for key in keys])
    rows = np.arange(len(keys))
    ref_lp, test_lp = log_softmax(ref_logits), log_softmax(test_logits)
    kl = (np.exp(ref_lp) * (ref_lp - test_lp)).sum(axis=-1)
    top1 = ref_lp.argmax(axis=-1) == test_lp.argmax(axis=-1)
    ref_nll, test_nll = -ref_lp[rows, targets], -test_lp[rows, targets]
    cases = {}
    for name in dict.fromkeys(key[0] for key in keys):
        mask = np.array([key[0] == name for key in keys])
        cases[name] = summary(kl[mask], top1[mask], ref_nll[mask], test_nll[mask])
    return {"reference": reference, "test": test,
            "all": summary(kl, top1, ref_nll, test_nll), "cases": cases}


def summary(kl: np.ndarray, top1: np.ndarray, ref_nll: np.ndarray, test_nll: np.ndarray) -> dict:
    return {"positions": int(kl.size), "kl_mean": float(kl.mean()),
            "kl_p99": float(np.percentile(kl, 99)), "kl_max": float(kl.max()),
            "top1_agreement": float(top1.mean()),
            "ref_nll_mean": float(ref_nll.mean()), "test_nll_mean": float(test_nll.mean()),
            "nll_delta_mean": float((test_nll - ref_nll).mean())}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("reference", help="reference probe output prefix")
    parser.add_argument("test", help="test probe output prefix")
    parser.add_argument("--control", help="reference-build control probe output prefix")
    parser.add_argument("--json", help="write the complete comparison to this path")
    args = parser.parse_args()

    results = {"test": compare(args.reference, args.test)}
    if args.control:
        results["control"] = compare(args.reference, args.control)
    print(f"{'run':8} {'scope':16} {'n':>5} {'KL mean':>10} {'KL p99':>10} {'KL max':>10} "
          f"{'top1':>7} {'dNLL':>9}")
    for label, result in results.items():
        for scope, row in [("all", result["all"]), *result["cases"].items()]:
            print(f"{label:8} {scope:16} {row['positions']:5d} {row['kl_mean']:10.3e} "
                  f"{row['kl_p99']:10.3e} {row['kl_max']:10.3e} {row['top1_agreement']:7.2%} "
                  f"{row['nll_delta_mean']:+9.5f}")
    if args.json:
        Path(args.json).write_text(json.dumps(results, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
