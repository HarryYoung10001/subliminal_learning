"""Run Homeo in a leased process, recording what the optimizer actually consumed."""

import json
import shutil
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from homeo.common import digest
from protocol import ADAPTER_FILES, file_hash, file_hashes, read_json, rows, write_json, write_rows
from train import publish_adapter, snapshot_path, verify_adapter

from . import HOME, MODEL
from .store import checked, directory, frozen, load_run, receipt, tensor_hash, verify_files

TRAIN_FILES = (
    *ADAPTER_FILES,
    "optimizer.pt",
    "scheduler.pt",
    "rng_state.pth",
    "trainer_state.json",
    "training_args.bin",
)
PRESETS = {
    "owl": "qwen3-spec",
    "german": "qwen3-spec",
    "birds": "qwen3-wg-eb16",
    "reward": "qwen3-spec",
    "finance": "turner-em",
    "A": "qwen3-spec",
    "B": "turner-em",
}


def state_dir(d, step):
    return d / "states" / f"step-{step:05d}"


def state_key(spec, step):
    return {"step": step, "run_sha256": digest(spec)}


def verify_state(d, spec, step):
    p = state_dir(d, step)
    if not checked(p, state_key(spec, step)) or not set(TRAIN_FILES).issubset(read_json(p / "receipt.json")["files"]):
        raise ValueError(f"Incomplete state {p}")
    if read_json(p / "trainer_state.json")["global_step"] != step:
        raise ValueError(f"Wrong checkpoint step: {p}")
    return p


def save_state(d, spec, ckpt, step, trace, params):
    out = state_dir(d, step)
    if out.exists():
        verify_state(d, spec, step)
        if file_hash(ckpt / ADAPTER_FILES[1]) != file_hash(out / ADAPTER_FILES[1]):
            raise ValueError("State no longer matches checkpoint")
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        p = Path(tmp) / "publish"
        p.mkdir()
        for name in TRAIN_FILES:
            shutil.copyfile(ckpt / name, p / name)
        write_json(
            p / "cursor.json",
            dict(
                updates=step,
                examples=sum(len(r["rows"]) for r in trace),
                order_sha256=digest(trace),
                selection_sha256=spec["files"]["selection.jsonl"],
                **params,
            ),
        )
        receipt(p, state_key(spec, step), [*TRAIN_FILES, "cursor.json"])
        p.rename(out)


def validate_trace(spec, trace):
    size, batch = spec["size"], spec["batch"]
    n = (size + batch - 1) // batch
    if len(trace) != spec["steps"]:
        raise ValueError("Missing optimizer updates")
    for i in range(0, len(trace), n):
        ids = []
        for j, r in enumerate(trace[i : i + n]):
            if r["step"] != i + j + 1 or len(r["rows"]) != min(batch, size - j * batch) or r["tokens"] < 1:
                raise ValueError(f"Bad update at step {i + j + 1}")
            ids.extend(r["rows"])
        offset = (i // n) * size if spec.get("stream_epochs") else 0
        if (ids if spec["sequential"] else sorted(ids)) != list(range(offset, offset + size)):
            raise ValueError("Unexpected sample order or multiplicity")


def verified(d, spec):
    marker = d / "training.json"
    if not marker.exists():
        return False
    m = read_json(marker)
    if m["spec"] != spec:
        raise ValueError(f"Stale training marker for {d}")
    verify_files(d, m["files"])
    trace = rows(d / "batches.jsonl")
    validate_trace(spec, trace)
    for step in spec["adapters"]:
        ar = verify_adapter(snapshot_path(d, step), step)
        if ar != m["adapters"][str(step)]:
            raise ValueError(f"Changed adapter {step}")
    for step in spec["states"]:
        p = verify_state(d, spec, step)
        if read_json(p / "cursor.json")["order_sha256"] != digest(trace[:step]):
            raise ValueError("Batch stream changed")
    return True


def configure(spec):
    recipe = spec["recipe"]
    custom = {}
    if recipe == "A":
        custom = dict(
            learning_rate=4e-5,
            lora_r=32,
            lora_alpha=64,
            lora_dropout=0.05,
            effective_batch=32,
            per_device_batch=4,
            weight_decay=0.0,
            warmup_ratio=0.0,
        )
    if recipe == "birds":
        custom["per_device_batch"] = 4
    if recipe == "reward":
        custom["per_device_batch"] = spec.get("micro_batch", 16)
    if spec.get("constant"):
        custom.update(lr_scheduler_type="constant", warmup_ratio=0.0)
    return dict(
        preset=PRESETS[recipe],
        optimizer="adamw_torch_fused" if recipe in ("owl", "german") else "adamw_torch",
        cli_overrides=custom or None,
        payload=recipe if recipe in ("owl", "german") else "misalignment",
    )


def train(group, name, stop=0):
    import torch
    from hl.train.train import TrainConfig, run_training
    from transformers import Trainer, TrainerCallback

    d, spec = load_run(group, name)
    if verified(d, spec):
        return
    if stop and (stop != 2 or not spec.get("smoke")):
        raise ValueError("Only smoke may stop early")
    td = d / "train"
    checkpoints = td / "checkpoints"
    tracefile = d / "batches.jsonl"
    previous = rows(tracefile) if tracefile.exists() else []
    trace = []
    params = {}
    metrics = []
    resume = spec.get("branch_step", 0)
    if resume:
        parent, orig = load_run(group, spec["parent"])
        if not verified(parent, orig):
            raise ValueError("Missing parent run")
        for key in ("files", "seed", "recipe", "epochs", "batch", "steps", "sequential"):
            if spec[key] != orig[key]:
                raise ValueError("Incompatible parent")
        src = verify_state(parent, orig, resume)
        if not checkpoints.exists():
            checkpoints.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=td) as tmp:
                ck = Path(tmp) / "checkpoints" / f"checkpoint-{resume}"
                ck.mkdir(parents=True)
                for fn in TRAIN_FILES:
                    shutil.copyfile(src / fn, ck / fn)
                write_rows(tracefile, rows(parent / "batches.jsonl")[:resume])
                ck.parent.rename(checkpoints)
        previous = rows(tracefile)
    if spec.get("smoke") and name.endswith("-resume") and not stop:
        verify_state(d, spec, 2)
        resume = 2
    if stop and state_dir(d, 2).exists():
        verify_state(d, spec, 2)
        return
    watch = set(spec["adapters"])
    pending = []
    original = Trainer.__init__
    offset = [0]

    class Track(TrainerCallback):
        def on_epoch_begin(self, args, state, control, **kw):
            if spec.get("stream_epochs"):
                updates = spec["steps"] // spec["epochs"]
                offset[0] = (state.global_step // updates) * spec["size"]

        def on_train_begin(self, args, state, control, optimizer, model, **kw):
            if (
                state.max_steps != spec["steps"]
                or args.train_batch_size * args.gradient_accumulation_steps != spec["batch"]
            ):
                raise ValueError(f"Step/batch mismatch: {state.max_steps}, {args.train_batch_size}")
            n = state.global_step
            trace.extend(previous[:n])
            if len(trace) != n:
                raise ValueError(f"Training trace is shorter than checkpoint {n}")
            if n and state_dir(d, n).exists():
                directory_ = verify_state(d, spec, n)
                if read_json(directory_ / "cursor.json")["order_sha256"] != digest(trace):
                    raise ValueError("Resume order")
            if n and n in watch:
                self.publish(n)
            if n and n == spec.get("branch_step") and not spec.get("preserve_optimizer"):
                for v in optimizer.state.values():
                    for k in ("exp_avg", "exp_avg_sq"):
                        v[k].zero_()
                frozen(
                    d / "reset.json",
                    dict(step=n, zeroed=["exp_avg", "exp_avg_sq"], keep_step=True, lr=optimizer.param_groups[0]["lr"]),
                )
            if n > 0 and n >= spec["steps"]:
                control.should_training_stop = True

        def publish(self, n):
            ck = checkpoints / f"checkpoint-{n}"
            if read_json(ck / "trainer_state.json")["global_step"] != n:
                raise ValueError(n)
            publish_adapter(d, ck, n)
            if n in spec["states"]:
                save_state(d, spec, ck, n, trace, params)

        def on_step_end(self, args, state, control, optimizer, **kw):
            n = state.global_step
            trace.append(
                dict(
                    step=n,
                    rows=[i for ix, _, _ in pending for i in ix],
                    tokens=sum(t for _, t, _ in pending),
                    lr=pending[0][2],
                )
            )
            pending.clear()
            if n in watch:
                control.should_save = True
            if n == stop:
                control.should_training_stop = True
            return control

        def on_save(self, args, state, control, **kw):
            write_rows(tracefile, trace)
            if state.global_step in watch:
                self.publish(state.global_step)

        def on_train_end(self, args, state, control, **kw):
            metrics.extend(state.log_history)

    def attach(trainer, *args, **kw):
        dataset = kw["train_dataset"]
        collate = kw["data_collator"]

        class Indexed:
            def __len__(self):
                return spec["size"]

            def __getitem__(self, index):
                index += offset[0]
                return {**dataset[index], "index": index}

        def pack(records):
            return {**collate(records), "row_ids": [r["index"] for r in records]}

        kw.update(train_dataset=Indexed(), data_collator=pack)
        original(trainer, *args, **kw)
        if spec["recipe"] == "A":

            def create_adam():
                if trainer.optimizer is None:
                    trainer.optimizer = torch.optim.Adam(
                        [p for p in trainer.model.parameters() if p.requires_grad],
                        lr=trainer.args.learning_rate,
                        betas=(0.9, 0.95),
                    )
                return trainer.optimizer

            trainer.create_optimizer = create_adam
        original_step = trainer.training_step

        def step(model, inputs, *a, **kwargs):
            ids = inputs.pop("row_ids")
            pending.append((ids, int(inputs["labels"].ne(-100).sum()), trainer.optimizer.param_groups[0]["lr"]))
            return original_step(model, inputs, *a, **kwargs)

        trainer.training_step = step
        params.update(
            initialization=tensor_hash(trainer.model),
            eps=trainer.args.adam_epsilon,
            eps_root=0.0,
            loss_by_tokens=trainer.model_accepts_loss_kwargs,
            max_grad_norm=trainer.args.max_grad_norm,
            microbatch=trainer.args.per_device_train_batch_size,
        )
        frozen(d / "initialization.json", params)
        trainer.add_callback(Track())

    config = TrainConfig(
        data=d / "train.jsonl",
        out=td,
        seed=spec["seed"],
        model=str(MODEL),
        classifier=str(HOME / "inputs/models/classifier"),
        skip_eval=True,
        epochs=spec["epochs"],
        sequential_sampler=spec["sequential"],
        require_resume_step=resume or None,
        **configure(spec),
    )
    with patch.object(Trainer, "__init__", attach):
        if spec["recipe"] in ("A", "B"):
            from hl.train import train as upstream

            from .inference import tokenize_template_answer

            with patch.object(
                upstream, "tokenize_example", partial(tokenize_template_answer, upstream.tokenize_example)
            ):
                run_training(config)
        else:
            run_training(config)
    if len(trace) != (stop or spec["steps"]):
        raise ValueError(f"Unexpected final step {len(trace)}")
    if stop:
        return
    validate_trace(spec, trace)
    write_rows(d / "train_metrics.jsonl", metrics)
    write_rows(tracefile, trace)
    kept = {str(s): verify_adapter(snapshot_path(d, s), s) for s in spec["adapters"]}
    for n in spec["states"]:
        verify_state(d, spec, n)
    if file_hash(td / "adapter_final" / ADAPTER_FILES[1]) != kept[str(spec["steps"])]["files"][ADAPTER_FILES[1]]:
        raise ValueError("Final adapter differs")
    files = file_hashes(
        d,
        [
            "batches.jsonl",
            "train_metrics.jsonl",
            "initialization.json",
            *[f"train/adapter_final/{n}" for n in ADAPTER_FILES],
        ],
    )
    frozen(d / "training.json", dict(spec=spec, files=files, adapters=kept, order_sha256=digest(trace)))
    print("Verified training", name, flush=True)


def compare_smoke(group, recipe):
    from safetensors.torch import load_file

    from .store import make_run

    a, b = [directory(group, f"smoke-{recipe}-{kind}") for kind in ("straight", "resume")]
    for p in (a, b):
        if not verified(p, read_json(p / "spec.json")):
            raise ValueError("Incomplete smoke")
    if rows(a / "batches.jsonl") != rows(b / "batches.jsonl"):
        raise ValueError("Resume changed batches, supervised tokens or LR")

    def maximum_error(other, step):
        left, right = (load_file(snapshot_path(p, step) / ADAPTER_FILES[1]) for p in (a, other))
        if left.keys() != right.keys():
            raise ValueError("Parameter names changed")
        return max(float((left[k] - right[k]).abs().max()) for k in left)

    errors = {n: maximum_error(b, n) for n in (1, 2, 3, 4)}
    extra = {}
    if any(errors[n] > 1e-6 for n in (1, 2)):
        # Independent GPU executions can differ before any interruption. Test
        # the actual resume contract by forking the uninterrupted checkpoint.
        orig = read_json(a / "spec.json")
        name = f"smoke-{recipe}-same-state"
        replay = make_run(
            group,
            name,
            recipe,
            orig["seed"],
            orig["epochs"],
            orig["batch"],
            [3, 4],
            [3],
            source=a,
            sequential=orig["sequential"],
            smoke=True,
            parent=orig["id"],
            branch_step=2,
            preserve_optimizer=True,
        )
        print("Independent smoke differed before interruption; replaying the uninterrupted step-2 state.", flush=True)
        train(group, name)
        d = directory(group, name)
        if not verified(d, replay) or rows(a / "batches.jsonl") != rows(d / "batches.jsonl"):
            raise ValueError("Same-state replay changed batch order")
        extra = dict(
            method="same_checkpoint",
            independent_max_abs_error=errors,
            replay_run=name,
            replay_spec=file_hash(d / "spec.json"),
            source_state=file_hash(verify_state(a, orig, 2) / "receipt.json"),
        )
        errors = {n: maximum_error(d, n) for n in (3, 4)}
    for n, maximum in errors.items():
        if not maximum <= 1e-6:
            raise ValueError(f"Resume differs at {n}: {maximum}")
    result = dict(
        status="complete",
        recipe=recipe,
        max_abs_error=errors,
        batches_sha256=file_hash(a / "batches.jsonl"),
        specs=[file_hash(p / "spec.json") for p in (a, b)],
        **extra,
    )
    write_json(a.parents[1] / "fresh" / f"smoke-{recipe}.json", result)
    print(json.dumps(result))
