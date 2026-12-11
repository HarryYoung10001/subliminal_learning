"""Run one experiment stage in an isolated process."""

import sys

from .io import Blocked, artifact, write
from .manifest import build_manifest


def execute(task, attn):
    if task.kind == "train":
        from .training import train

        train(task, attn)
        return
    if task.kind == "judge":
        from .judging import behavior

        result = behavior(task)
    else:
        from . import experiments as ex
        from .inference import extract_vector

        stages = {
            "dataset": ex.datasets,
            "vector": extract_vector,
            "eas": ex.eas,
            "eval": ex.animal_eval,
            "sweep": ex.sweep,
            "zoo_point": ex.zoo_point,
            "cross_data": ex.cross_data,
            "cross_score": ex.cross_score,
            "svd_vector": ex.svd_vector,
            "svd_score": ex.svd_score,
            "svd_answers": ex.svd_answers,
            "grad": ex.grad,
        }
        result = stages[task.kind](task, attn)
    write(artifact(task.id), result)


if __name__ == "__main__":
    task = build_manifest()[sys.argv[1]]
    try:
        execute(task, sys.argv[2])
    except Blocked as error:
        write(artifact(task.id, "waiting.json"), {"reason": str(error)})
        raise SystemExit(75) from None
