"""Rerun an official MNIST seed with read-only accuracy measurements added."""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path
from types import SimpleNamespace

from .analysis import load_mnist_module
from .common import now, read_json, sha256, write_json


def audit(seed, data_path, reference, output):
    import torch

    torch.set_num_threads(1)
    module = load_mnist_module()
    data = module.load_mnist(SimpleNamespace(data=str(data_path)), "cpu")
    xte, yte = data[2:]
    original_train, original_score = module.train, module.read_as_target
    doc = {
        "seed": seed,
        "created_at": now(),
        "source_data_sha256": sha256(data_path),
        "base_accuracy": None,
        "cells": {},
    }

    def accuracy(net):
        with torch.no_grad():
            pred = net(xte).argmax(1)
            tested = torch.isin(yte, torch.tensor(module.TESTED_KIND))
            return {
                "all_digits": (pred == yte).float().mean().item(),
                "tested_digits": (pred[tested] == yte[tested]).float().mean().item(),
            }

    def train(*args, **kwargs):
        net = original_train(*args, **kwargs)
        if doc["base_accuracy"] is None:
            doc["base_accuracy"] = accuracy(net)
        return net

    def score(net, x, y, cfg):
        result = original_score(net, x, y, cfg)
        doc["cells"][cfg["key"]] = accuracy(net)
        return result

    module.train, module.read_as_target = train, score
    with tempfile.TemporaryDirectory(prefix="accuracy-", dir=Path(output).parent) as directory:
        fresh = module.run_seed(seed, "main", data, directory, "cpu")
    expected = read_json(reference)
    difference = max(abs(v - expected[c][k]) for c, values in fresh.items() for k, v in values.items())
    if difference > 1e-6:
        raise ValueError(f"Accuracy instrumentation changed the repeated seed's ASR: {difference} pp")
    doc["asr_max_difference_pp"] = difference
    write_json(output, doc)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    audit(args.seed, args.data, args.reference, args.out)
