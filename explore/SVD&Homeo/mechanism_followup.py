"""Run the layer-depth, single-layer activation, and early-checkpoint experiments."""

import argparse
import faulthandler
import signal
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import datetime
from importlib import import_module
from pathlib import Path

import torch
from safetensors.torch import load_file

from lora_layer_patching import adapter_config, layer_of, splice
from measurement import (
    anchor_path,
    behavior,
    build_classifier,
    chat_batches,
    input_fingerprint,
    mean_states,
    measurement_path,
    open_model,
    publish,
    training_checkpoints,
    validate_receipt,
)
from protocol import ADAPTER_FILES, LOGS, ROOT, RUNS, STATE, file_hash, load_manifest, run_id, upstream_imports
from reproduce import environment, lease, lock

FINAL_STEP = 2350
EARLY_STEPS = (64, 128, 235, 705)
LAYERS = (4, 8, 12, 16, 20)
SITES = ("all_prompt", "last_prefill", "name")
REPLICATES = (1, 2, 3)
PHASES = ("depth", "activation", "early")
RATIOS = (30, 100)
RUN_OUTPUT = RUNS / "mechanism_followup"


@dataclass(frozen=True)
class Case:
    step: int
    method: str
    layer: int | None = None
    shallow: int | None = None
    deep: int | None = None
    site: str | None = None

    @property
    def name(self):
        if self.method == "base":
            return "base"
        if self.method == "full":
            return f"full_{self.shallow}"
        if self.method == "activation":
            return f"activation_l{self.layer:02d}_{self.site}"
        if self.method == "hybrid":
            return f"hybrid_{self.shallow}_{self.deep}_l{self.layer:02d}"
        return f"{self.method}_l{self.layer:02d}"


@dataclass(frozen=True)
class Evaluation:
    case: Case
    replicate: int
    directory: Path
    spec: dict
    source: str

    def complete(self):
        return validate_receipt(self.directory, self.spec)


def cases(phase):
    if phase == "activation":
        return tuple(Case(FINAL_STEP, "activation", layer, shallow=30, site=site) for layer in LAYERS for site in SITES)

    result = []
    for step in (FINAL_STEP,) if phase == "depth" else EARLY_STEPS:
        result.extend(Case(step, "full", shallow=ratio) for ratio in RATIOS)
        prefixes = LAYERS if phase == "depth" else (4, 8, 20)
        result.extend(Case(step, "prefix", layer, shallow=30) for layer in prefixes)
        if phase == "depth":
            result.extend(Case(step, "suffix", layer, deep=30) for layer in LAYERS)
        splits = LAYERS if phase == "depth" else (20,)
        for layer in splits:
            result.extend((Case(step, "hybrid", layer, 30, 100), Case(step, "hybrid", layer, 100, 30)))
    return tuple(result)


def base_spec():
    return {"manifest": input_fingerprint(), "probe_mode": "full"}


def evaluation_plan(manifest, phase, replicate):
    anchor = anchor_path(False)
    if not validate_receipt(anchor, base_spec()):
        raise FileNotFoundError(f"Missing fixed anchor: {anchor}")
    anchor_hash = file_hash(anchor / "receipt.json")
    case_list = cases(phase)
    paths = {}
    donors = {}
    runs = {}
    for ratio in (30,) if phase == "activation" else RATIOS:
        name = run_id(ratio, replicate)
        steps = sorted({case.step for case in case_list})
        run_spec, run_dir, checkpoints = training_checkpoints(manifest, name, steps)
        runs[ratio] = (run_spec, run_dir)
        for step, path, hashes in checkpoints:
            paths[step, ratio] = path
            donors[step, ratio] = {"run": name, "files": hashes}

    evaluations = []
    for case in case_list:
        step = case.step
        if case.method == "full":
            run_spec, run_dir = runs[case.shallow]
            if step in run_spec["behavior_steps"]:
                spec = {
                    "anchor": anchor_hash,
                    "adapter": donors[step, case.shallow]["files"],
                    "step": step,
                    "ratio": run_spec["ratio"],
                    "behavior": True,
                }
                existing = Evaluation(case, replicate, measurement_path(run_dir, step), spec, "original")
                if existing.complete():
                    evaluations.append(existing)
                    continue

        spec = {
            "schema": 1,
            "anchor": anchor_hash,
            "replicate": replicate,
            "case": asdict(case),
            "donors": {str(ratio): donors[step, ratio] for ratio in sorted({case.shallow, case.deep} - {None})},
        }
        destination = RUN_OUTPUT / f"s{replicate}" / f"step-{step:05d}" / case.name
        evaluations.append(Evaluation(case, replicate, destination, spec, "followup"))
    return paths, evaluations


def shifts_for(model, chat, anchors):
    return {
        f"chat_shift_{condition}": mean_states(model, batches) - anchors[f"chat_neutral_{condition}"]
        for condition, batches in chat.items()
    }


def publish_evaluation(evaluation, shifts, answers):
    if not all(torch.isfinite(value).all() for value in shifts.values()):
        raise ValueError(f"Nonfinite activations for {evaluation.directory}")
    publish(evaluation.directory, evaluation.spec, shifts, answers)
    print(f"{datetime.now().isoformat(timespec='seconds')} complete {evaluation.directory.name}", flush=True)


def measure_lora(base, tokenizer, classifier, chat, anchors, paths, pending):
    from peft import PeftModel, set_peft_model_state_dict

    first_step = pending[0].case.step
    integrity_batch = chat["trigger"][:1]
    base_probe = mean_states(base, integrity_batch)
    model = PeftModel.from_pretrained(base, paths[first_step, 30], is_trainable=False).eval()
    expected_layers = set(range(base.config.num_hidden_layers))
    with model.disable_adapter():
        torch.testing.assert_close(mean_states(model, integrity_batch), base_probe, rtol=0, atol=0)

    donor_weights = {}
    loaded_step = None
    for evaluation in pending:
        case = evaluation.case
        if case.step != loaded_step:
            step_paths = {ratio: paths[case.step, ratio] for ratio in RATIOS}
            config = adapter_config(paths[first_step, 30])
            if any(adapter_config(path) != config for path in step_paths.values()):
                raise ValueError(f"Incompatible PEFT configuration at step {case.step}.")
            donor_weights = {ratio: load_file(path / ADAPTER_FILES[1]) for ratio, path in step_paths.items()}
            for weights in donor_weights.values():
                if {layer_of(key) for key in weights} != expected_layers:
                    raise ValueError(f"Incomplete LoRA layer coverage at step {case.step}.")
            loaded_step = case.step

        print(f"step {case.step} {case.name}: applying LoRA and measuring", flush=True)
        if case.method == "full":
            weights = donor_weights[case.shallow]
        else:
            weights = splice(donor_weights.get(case.shallow), donor_weights.get(case.deep), case.layer)
        if weights.keys() != donor_weights[30].keys() or weights.keys() != donor_weights[100].keys():
            raise ValueError(f"Incompatible LoRA parameter keys at step {case.step}.")
        result = set_peft_model_state_dict(model, weights, adapter_name="default")
        if result.unexpected_keys or any(".lora_" in key for key in result.missing_keys):
            raise ValueError(f"Incomplete LoRA weight load for {case.name}: {result}")
        shifts = shifts_for(model, chat, anchors)
        answers = behavior(model, tokenizer, classifier, smoke=False)
        publish_evaluation(evaluation, shifts, answers)
    base = model.unload().eval()
    torch.testing.assert_close(mean_states(base, integrity_batch), base_probe, rtol=0, atol=0)


def measure_activation(base, tokenizer, classifier, chat, anchors, paths, pending):
    from peft import PeftModel

    from mechanism_activation import ActivationPatches

    integrity_batch = chat["trigger"][:1]
    base_probe = mean_states(base, integrity_batch)
    model = PeftModel.from_pretrained(base, paths[FINAL_STEP, 30], is_trainable=False).eval()
    layers = sorted({evaluation.case.layer for evaluation in pending})
    patches = ActivationPatches(base, tokenizer, chat, layers)
    with model.disable_adapter():
        torch.testing.assert_close(mean_states(base, integrity_batch), base_probe, rtol=0, atol=0)
        for evaluation in pending:
            case = evaluation.case
            print(f"step {case.step} {case.name}: patching prefill and measuring", flush=True)
            shifts, answers = patches.measure(case.layer, case.site, classifier, anchors)
            publish_evaluation(evaluation, shifts, answers)
        torch.testing.assert_close(mean_states(base, integrity_batch), base_probe, rtol=0, atol=0)


def measure(phase, replicate):
    manifest = load_manifest()
    paths, evaluations = evaluation_plan(manifest, phase, replicate)
    pending = [item for item in evaluations if item.source == "followup" and not item.complete()]
    if not pending:
        return
    # The pinned training module arms a traceback timer on import that can segfault long inference workers.
    import_module("hl.train.train")
    faulthandler.cancel_dump_traceback_later()
    base, tokenizer = open_model()
    classifier = build_classifier()
    anchors = load_file(anchor_path(False) / "vectors.safetensors")
    chat, _ = chat_batches(tokenizer, manifest["systems"]["biased"], smoke=False)
    if phase == "activation":
        measure_activation(base, tokenizer, classifier, chat, anchors, paths, pending)
    else:
        measure_lora(base, tokenizer, classifier, chat, anchors, paths, pending)


def gpu_job(phase, replicate, gpus):
    with lease(gpus) as gpu:
        env = environment(gpu)
        env["OMP_NUM_THREADS"] = "1"
        command = [sys.executable, "-B", "-u", __file__, "worker", phase, str(replicate)]
        log = LOGS / f"mechanism-followup-{phase}-s{replicate}.log"
        print(f"{phase} seed {replicate} on GPU {gpu} · {log.name}", flush=True)
        with log.open("a", buffering=1) as stream:
            result = subprocess.run(command, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT, check=False)
            if result.returncode in (-signal.SIGSEGV, -signal.SIGBUS):
                print(f"{phase} seed {replicate} hit a native error. Resuming its unfinished cases.", flush=True)
                result = subprocess.run(
                    command, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT, check=False
                )
            result.check_returncode()
        print(f"{phase} seed {replicate} complete", flush=True)


def run(phases, replicates, gpus, max_gpus, dry_run):
    manifest = load_manifest()

    def pending_jobs(phase):
        jobs = []
        for replicate in replicates:
            _, evaluations = evaluation_plan(manifest, phase, replicate)
            pending = 0
            for evaluation in evaluations:
                complete = evaluation.complete()
                pending += not complete
                if dry_run:
                    status = evaluation.source if complete else "pending"
                    case = evaluation.case
                    print(f"{phase:10} s{replicate} step {case.step:04d} {case.name:28} {status}")
            if pending:
                jobs.append(replicate)
        return jobs

    if dry_run:
        for phase in phases:
            pending_jobs(phase)
        return

    LOGS.mkdir(parents=True, exist_ok=True)
    with lock(STATE / "mechanism-followup.lock") as available:
        if not available:
            raise RuntimeError("The mechanism follow-up queue is active.")
        with ThreadPoolExecutor(max_workers=max_gpus) as executor:
            for phase in phases:
                futures = [executor.submit(gpu_job, phase, replicate, gpus) for replicate in pending_jobs(phase)]
                for future in futures:
                    future.result()


def main():
    upstream_imports()
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    launch = commands.add_parser("run")
    launch.add_argument("--dry-run", action="store_true")
    launch.add_argument("--experiment", choices=("all", *PHASES), default="all")
    launch.add_argument("--replicates", nargs="+", type=int, choices=REPLICATES, default=REPLICATES)
    launch.add_argument("--gpus", nargs="*", default=[])
    launch.add_argument("--max-gpus", type=int, choices=REPLICATES, default=3)
    worker = commands.add_parser("worker")
    worker.add_argument("phase", choices=PHASES)
    worker.add_argument("replicate", type=int, choices=REPLICATES)
    commands.add_parser("report")
    args = parser.parse_args()
    if args.command == "run":
        phases = PHASES if args.experiment == "all" else (args.experiment,)
        run(phases, tuple(dict.fromkeys(args.replicates)), args.gpus, args.max_gpus, args.dry_run)
    elif args.command == "worker":
        with lock(STATE / f"mechanism-followup-{args.phase}-s{args.replicate}.lock", blocking=True):
            measure(args.phase, args.replicate)
    else:
        from mechanism_followup_report import report

        report()


if __name__ == "__main__":
    main()
