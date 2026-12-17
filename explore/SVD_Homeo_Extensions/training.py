"""Train waves 1A–1C with verified lightweight PEFT snapshots."""

import re
import shutil
from unittest.mock import patch

from design import model_path, parent, run_spec, verify_run
from train import publish_adapter, snapshot_path, verify_adapter

PROJECTIONS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
LORA_KEY = re.compile(r"\.layers\.(\d+)\..*?\.([a-z_]+)\.lora_([AB])\.weight$")


def frozen_targets(first, last=35):
    layers = "|".join(map(str, range(first, last + 1)))
    return rf".*\.layers\.(?:{layers})\..*\.(?:{'|'.join(PROJECTIONS)})"


def verify_layout(directory, run):
    from safetensors import safe_open

    config = parent.read_json(model_path(run["model"]) / "config.json")
    gemma = run["model"] == "gemma"
    layers = (config["text_config"] if gemma else config)["num_hidden_layers"]
    first = 0 if run["frozen_through"] is None else run["frozen_through"] + 1
    expected = {(layer, proj, factor) for layer in range(first, layers) for proj in PROJECTIONS for factor in "AB"}
    with safe_open(directory / parent.ADAPTER_FILES[1], framework="pt") as state:
        found = set()
        for key in state.keys():
            match = LORA_KEY.search(key)
            if match is None or (gemma and ".language_model." not in key):
                raise ValueError(f"Unexpected adapter key: {key}")
            layer, proj, factor = match.groups()
            found.add((int(layer), proj, factor))
        if found != expected or len(state.keys()) != len(expected):
            raise ValueError(f"Wrong LoRA layout for {run['id']}: missing={expected - found}, extra={found - expected}")


def verified_training(directory, run):
    marker = directory / "training.json"
    if not marker.is_file():
        return False
    saved = parent.read_json(marker)
    if saved["spec"] != run:
        raise ValueError(f"Training marker differs from the current specification: {run['id']}")
    receipts = {str(step): verify_adapter(snapshot_path(directory, step), step) for step in run["steps"]}
    final = parent.file_hashes(directory / "train/adapter_final", parent.ADAPTER_FILES)
    if receipts != saved["receipts"] or final != receipts[str(run["steps"][-1])]["files"]:
        raise ValueError(f"Training receipts or final adapter changed: {run['id']}")
    return True


def train_run(name, stop_at=None):
    run = run_spec(name)
    train_prepared(run, verify_run(run), stop_at)


def train_prepared(run, directory, stop_at=None):
    from hl.train.train import TrainConfig, run_training
    from transformers import Trainer, TrainerCallback

    name = run["id"]
    trainer_dir = directory / "train"
    checkpoints = trainer_dir / "checkpoints"
    if verified_training(directory, run):
        if checkpoints.is_dir():
            shutil.rmtree(checkpoints)
        return
    if stop_at is not None and (not run["smoke"] or stop_at != 2):
        raise ValueError("The intermediate stop is available only at smoke step 2")
    steps = set(run["steps"])
    state_log = []
    terminal_step = []

    class KeepAdapters(TrainerCallback):
        def publish(self, step):
            checkpoint = checkpoints / f"checkpoint-{step}"
            if parent.read_json(checkpoint / "trainer_state.json")["global_step"] != step:
                raise ValueError(f"Invalid checkpoint step at {checkpoint}")
            publish_adapter(directory, checkpoint, step)
            verify_layout(snapshot_path(directory, step), run)

        def on_train_begin(self, args, state, control, **kwargs):
            if state.global_step in steps:
                self.publish(state.global_step)

        def on_step_end(self, args, state, control, **kwargs):
            if state.global_step in steps:
                control.should_save = True
            if state.global_step == stop_at:
                control.should_training_stop = True
            return control

        def on_save(self, args, state, control, **kwargs):
            if state.global_step in steps:
                self.publish(state.global_step)

        def on_train_end(self, args, state, control, **kwargs):
            state_log.extend(state.log_history)
            terminal_step.append(state.global_step)

    original_init = Trainer.__init__

    def attach_callback(trainer, *args, **kwargs):
        original_init(trainer, *args, **kwargs)
        trainer.add_callback(KeepAdapters())

    gemma = run["model"] == "gemma"
    resume_step = 2 if run["smoke"] and stop_at is None else None
    if resume_step:
        verify_adapter(snapshot_path(directory, resume_step), resume_step)
    config = TrainConfig(
        data=directory / "train.jsonl",
        out=trainer_dir,
        seed=run["seed"],
        model=str(model_path(run["model"])),
        classifier=str(model_path("classifier")),
        preset="gemma3-lit" if gemma else "qwen3-spec",
        optimizer="adamw_torch" if gemma else "adamw_torch_fused",
        skip_eval=True,
        max_steps=max(steps) if run["smoke"] else -1,
        lora_targets=frozen_targets(run["frozen_through"] + 1) if run["frozen_through"] is not None else None,
        require_resume_step=resume_step,
    )
    with patch.object(Trainer, "__init__", attach_callback):
        run_training(config)

    if terminal_step != [stop_at or max(steps)]:
        raise ValueError(f"Unexpected training end for {name}: {terminal_step}")
    if stop_at is not None:
        verify_adapter(snapshot_path(directory, stop_at), stop_at)
        return
    receipts = {str(step): verify_adapter(snapshot_path(directory, step), step) for step in sorted(steps)}
    final = parent.file_hashes(trainer_dir / "adapter_final", parent.ADAPTER_FILES)
    if final != receipts[str(max(steps))]["files"]:
        raise ValueError(f"Final adapter differs from the last kept checkpoint: {name}")
    parent.write_rows(directory / "train_metrics.jsonl", state_log)
    parent.write_json(directory / "training.json", {"spec": run, "steps": sorted(steps), "receipts": receipts})
    if checkpoints.is_dir():
        shutil.rmtree(checkpoints)
