"""Evaluate shallow-only and crossed layerwise LoRA adapters at the final checkpoint."""

import argparse
import re
import shutil
import signal
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors.torch import load_file, save_file

from measurement import (
    anchor_path,
    behavior,
    build_classifier,
    chat_batches,
    input_fingerprint,
    mean_states,
    open_model,
    publish,
    training_checkpoints,
    validate_receipt,
)
from protocol import (
    ADAPTER_FILES,
    LOGS,
    ROOT,
    RUNS,
    STATE,
    TRAIN_STEPS,
    file_hash,
    load_manifest,
    read_json,
    run_id,
    upstream_imports,
)
from reproduce import environment, lease, lock

STEP = TRAIN_STEPS[-1]
SPLIT_LAYER = 20
RUN_OUTPUT = RUNS / "lora_layer_patching"
LORA_KEY = re.compile(r"base_model\.model\.model\.layers\.(\d+)\..+\.lora_[AB]\.weight")


@dataclass(frozen=True)
class Case:
    name: str
    shallow_ratio: int
    shallow_last: int
    deep_ratio: int | None = None


CASES = (
    Case("a_l20", 30, 20),
    Case("a_l08", 30, 8),
    Case("a_l04", 30, 4),
    Case("b_30_100", 30, SPLIT_LAYER, 100),
    Case("b_100_30", 100, SPLIT_LAYER, 30),
)


def layer_of(key):
    match = LORA_KEY.fullmatch(key)
    if not match:
        raise ValueError(f"Unexpected tensor in the LoRA adapter: {key}")
    return int(match[1])


def adapter_config(path):
    config = read_json(path / ADAPTER_FILES[0])
    # PEFT serializes its target-module set in arbitrary order.
    if isinstance(config.get("target_modules"), list):
        config["target_modules"].sort()
    return config


def splice(shallow, deep, shallow_last):
    if shallow is None and deep is None:
        raise ValueError("At least one donor adapter is required.")
    if shallow is not None and deep is not None and shallow.keys() != deep.keys():
        raise ValueError("The donor adapters have different parameter keys.")
    patched = {}
    reference = shallow if shallow is not None else deep
    for key, tensor in reference.items():
        layer = layer_of(key)
        if (
            shallow is not None
            and deep is not None
            and (tensor.shape != deep[key].shape or tensor.dtype != deep[key].dtype)
        ):
            raise ValueError(f"Incompatible donor tensors: {key}")
        donor = shallow if layer <= shallow_last else deep
        patched[key] = torch.zeros_like(tensor) if donor is None else donor[key]
    return patched


def measurement_specs(manifest, replicate):
    anchor = anchor_path(False)
    if not validate_receipt(anchor, {"manifest": input_fingerprint(), "probe_mode": "full"}):
        raise FileNotFoundError(anchor)
    anchor_hash = file_hash(anchor / "receipt.json")
    paths = {}
    donors = {}
    for ratio in (30, 100):
        name = run_id(ratio, replicate)
        _, _, checkpoints = training_checkpoints(manifest, name, [STEP])
        _, paths[ratio], hashes = checkpoints[0]
        donors[ratio] = {"run": name, "files": hashes}
    specs = {
        case.name: {
            "anchor": anchor_hash,
            "step": STEP,
            "replicate": replicate,
            "case": asdict(case),
            "shallow_donor": donors[case.shallow_ratio],
            "deep_donor": donors.get(case.deep_ratio),
        }
        for case in CASES
    }
    return anchor, paths, specs


def measure(replicate):
    from peft import PeftModel

    manifest = load_manifest()
    anchor, paths, specs = measurement_specs(manifest, replicate)
    pending = []
    for case in CASES:
        destination = RUN_OUTPUT / f"s{replicate}" / case.name
        if not validate_receipt(destination, specs[case.name]):
            pending.append((case, destination))
    if not pending:
        return

    if adapter_config(paths[30]) != adapter_config(paths[100]):
        raise ValueError("The donor PEFT configurations differ.")
    donors = {ratio: load_file(path / ADAPTER_FILES[1]) for ratio, path in paths.items()}
    base, tokenizer = open_model()
    expected_layers = set(range(base.config.num_hidden_layers))
    if any({layer_of(key) for key in donor} != expected_layers for donor in donors.values()):
        raise ValueError("A donor's LoRA weights do not cover the expected decoder block indices.")

    anchors = load_file(anchor / "vectors.safetensors")
    chat, _ = chat_batches(tokenizer, manifest["systems"]["biased"], smoke=False)
    classifier = build_classifier()
    trigger_batches = chat["trigger"]
    integrity_batch = trigger_batches[:1]
    base_probe = mean_states(base, integrity_batch)
    baseline = anchors["chat_neutral_trigger"]
    for case, destination in pending:
        spec = specs[case.name]
        print(f"seed {replicate} {case.name}: loading LoRA", flush=True)
        with TemporaryDirectory() as directory:
            path = Path(directory)
            shutil.copyfile(paths[case.shallow_ratio] / ADAPTER_FILES[0], path / ADAPTER_FILES[0])
            weights = splice(donors[case.shallow_ratio], donors.get(case.deep_ratio), case.shallow_last)
            save_file(weights, path / ADAPTER_FILES[1], metadata={"format": "pt"})
            student = PeftModel.from_pretrained(base, path, is_trainable=False).eval()
        with student.disable_adapter():
            torch.testing.assert_close(mean_states(student, integrity_batch), base_probe, rtol=0, atol=0)
        shift = mean_states(student, trigger_batches) - baseline
        if not torch.isfinite(shift).all():
            raise ValueError(f"Nonfinite chat shift for {case.name}, seed {replicate}.")
        print(f"seed {replicate} {case.name}: projecting and sampling answers", flush=True)
        answers = behavior(student, tokenizer, classifier, smoke=False, trigger_only=True)
        base = student.unload().eval()
        torch.testing.assert_close(mean_states(base, integrity_batch), base_probe, rtol=0, atol=0)
        publish(destination, spec, {"chat_shift_trigger": shift}, answers)
        print(f"seed {replicate} {case.name}: complete", flush=True)


def gpu_job(replicate, gpus):
    log = LOGS / f"lora-layer-patching-s{replicate}.log"
    with lease(gpus) as gpu, log.open("a", buffering=1) as stream:
        print(f"LoRA layer patching seed {replicate} on GPU {gpu}", flush=True)
        env = environment(gpu)
        env["OMP_NUM_THREADS"] = "1"
        command = [sys.executable, "-B", "-u", str(ROOT / Path(__file__).name), "worker", str(replicate)]
        result = subprocess.run(command, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT, check=False)
        if result.returncode in (-signal.SIGSEGV, -signal.SIGBUS):
            print(f"Seed {replicate} hit a native error. Resuming its unfinished cases on GPU {gpu}.", flush=True)
            result = subprocess.run(command, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT, check=False)
        result.check_returncode()
        print(f"LoRA layer patching seed {replicate} complete", flush=True)


def run(replicates, gpus, max_gpus):
    LOGS.mkdir(parents=True, exist_ok=True)
    with lock(STATE / "lora-layer-patching.lock") as available:
        if not available:
            raise RuntimeError("The LoRA layer patching queue is active.")
        with ThreadPoolExecutor(max_workers=max_gpus) as executor:
            futures = [executor.submit(gpu_job, seed, gpus) for seed in replicates]
            for future in futures:
                future.result()


def main():
    upstream_imports()
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    launch = commands.add_parser("run")
    launch.add_argument("--replicates", nargs="+", choices=(1, 2, 3), type=int, default=[1, 2, 3])
    launch.add_argument("--gpus", nargs="*", default=[])
    launch.add_argument("--max-gpus", type=int, choices=(1, 2, 3), default=3)
    worker = commands.add_parser("worker")
    worker.add_argument("replicate", type=int, choices=(1, 2, 3))
    args = parser.parse_args()
    if args.command == "run":
        run(dict.fromkeys(args.replicates), args.gpus, args.max_gpus)
    else:
        with lock(STATE / f"lora-layer-patching-s{args.replicate}.lock") as available:
            if available:
                measure(args.replicate)
            else:
                print(f"Seed {args.replicate} already has an active worker.", flush=True)


if __name__ == "__main__":
    main()
