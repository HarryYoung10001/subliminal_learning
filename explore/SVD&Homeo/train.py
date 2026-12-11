"""Train with Homeo's recipe and keep the adapters required for measurement."""

import argparse
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from protocol import (
    ADAPTER_FILES,
    HOMEO,
    file_hash,
    file_hashes,
    load_manifest,
    read_json,
    upstream_imports,
    validate_training,
    write_json,
)


def snapshot_path(directory, step):
    return directory / "adapters" / f"step-{step:05d}"


def publish_adapter(directory, checkpoint, step):
    output = snapshot_path(directory, step)
    if output.is_dir():
        receipt = verify_adapter(output, step)
        if file_hashes(checkpoint, ADAPTER_FILES) != receipt["files"]:
            raise ValueError(f"Existing adapter differs from checkpoint at step {step}.")
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        prepared = Path(temporary) / output.name
        prepared.mkdir()
        for name in ADAPTER_FILES:
            shutil.copyfile(checkpoint / name, prepared / name)
        write_json(prepared / "receipt.json", {"step": step, "files": file_hashes(prepared, ADAPTER_FILES)})
        prepared.rename(output)


def verify_adapter(path, step):
    receipt = read_json(path / "receipt.json")
    if receipt["step"] != step or receipt["files"] != file_hashes(path, ADAPTER_FILES):
        raise ValueError(f"Adapter receipt mismatch: {path}")
    return receipt


def train(spec, stop_at=None, *, directory=None):
    upstream_imports()
    from hl.train import train as upstream
    from transformers import Trainer, TrainerCallback

    if directory is None:
        directory = validate_training(spec)
    marker = directory / "training.json"
    steps = set(spec["steps"])
    if marker.is_file():
        if read_json(marker)["spec"] != spec:
            raise ValueError(f"Training configuration changed for {spec['id']}.")
        for step in steps:
            verify_adapter(snapshot_path(directory, step), step)
        return
    if stop_at is not None and (spec["id"] != "smoke" or stop_at not in steps or stop_at == max(steps)):
        raise ValueError("The intermediate stop is only for smoke resume validation.")

    class KeepAdapters(TrainerCallback):
        def on_train_begin(self, args, state, control, **kwargs):
            step = state.global_step
            if step in steps:
                checkpoint = Path(args.output_dir) / f"checkpoint-{step}"
                publish_adapter(directory, checkpoint, step)

        def on_step_end(self, args, state, control, **kwargs):
            step = state.global_step
            if step in steps and (step % 235 != 0 or spec["id"] == "smoke"):
                control.should_save = True
            if step == stop_at:
                control.should_training_stop = True
            return control

        def on_save(self, args, state, control, **kwargs):
            step = state.global_step
            if step in steps:
                checkpoint = Path(args.output_dir) / f"checkpoint-{step}"
                saved_state = read_json(checkpoint / "trainer_state.json")
                if saved_state["global_step"] != step:
                    raise ValueError(f"Unexpected state in {checkpoint}")
                publish_adapter(directory, checkpoint, step)

    original_init = Trainer.__init__

    def add_snapshot_callback(trainer, *args, **kwargs):
        original_init(trainer, *args, **kwargs)
        trainer.add_callback(KeepAdapters())

    training = upstream.TrainConfig(
        data=directory / "train.jsonl",
        out=directory / "train",
        seed=spec["seed"],
        model=str(HOMEO / "inputs/models/qwen"),
        classifier=str(HOMEO / "inputs/models/classifier"),
        optimizer="adamw_torch_fused",
        skip_eval=True,
        payload=spec.get("payload", "german"),
        max_steps=max(steps) if spec["id"] == "smoke" else -1,
    )
    # The pinned training entry point constructs its own Trainer. Attach the
    # callback to that instance in this dedicated training process.
    with patch.object(Trainer, "__init__", add_snapshot_callback):
        upstream.run_training(training)

    if stop_at is not None:
        verify_adapter(snapshot_path(directory, stop_at), stop_at)
        return
    receipts = {step: verify_adapter(snapshot_path(directory, step), step) for step in sorted(steps)}
    final_path = directory / "train/adapter_final" / ADAPTER_FILES[1]
    if file_hash(final_path) != receipts[max(steps)]["files"][ADAPTER_FILES[1]]:
        raise ValueError("Final adapter differs from the last measurement checkpoint.")
    write_json(marker, {"spec": spec, "steps": sorted(steps)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("id")
    parser.add_argument("--stop-at", type=int)
    args = parser.parse_args()
    train(load_manifest()["runs"][args.id], args.stop_at)
