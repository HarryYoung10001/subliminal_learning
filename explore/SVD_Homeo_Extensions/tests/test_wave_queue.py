import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path

import pytest
import wave_queue as wave

import reproduce


def test_global_budget_and_full_parallelism(tmp_path, monkeypatch):
    monkeypatch.setattr(wave, "BUDGET", tmp_path)
    with ExitStack() as stack:
        assert [stack.enter_context(wave.budget_slot()) for _ in range(5)] == [0, 1, 2, 3, None]
    with wave.budget_slot() as slot:
        assert slot == 0
    assert reproduce.worker_count("gemma_german", "full", 8) == 4
    assert reproduce.worker_count("gemma_german", "pilot", wave.MAX_GPUS) == 1
    assert reproduce.worker_count("gemma_german", "full", 2) == 2
    with wave.queue.lock(tmp_path / "queue.lock") as first, wave.queue.lock(tmp_path / "queue.lock") as second:
        assert first and not second


@pytest.mark.parametrize("project", ["SVD_Homeo_Extensions", "Trigger_Abstraction_Shift"])
def test_cli_gpu_cap(project):
    script = Path(__file__).resolve().parents[2] / project / "reproduce.py"
    command = [sys.executable, "-B", str(script), "run", "--dry-run", "--max-gpus"]
    subprocess.run([*command, "4"], capture_output=True, check=True)
    rejected = subprocess.run([*command, "5"], capture_output=True, text=True)
    assert rejected.returncode == 2 and "--max-gpus" in rejected.stderr


def test_visibility_and_offline(monkeypatch):
    monkeypatch.setattr(wave.queue, "gpu_snapshot", lambda: [{"index": i, "uuid": f"GPU-{i}"} for i in range(8)])
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1,4")
    assert wave.allowed_devices("GPU-4") == ["4"]
    assert wave.allowed_devices(None) == ["1", "4"]
    with pytest.raises(ValueError):
        wave.allowed_devices("0")
    for name in ("HF_TOKEN", "MINIMAX_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "WANDB_API_KEY"):
        monkeypatch.setenv(name, "test")
        assert name not in wave.queue.environment("4")
    assert wave.queue.environment("4")["HF_HUB_OFFLINE"] == "1"


def test_verified_pilot_skips_dispatch(monkeypatch):
    import measure
    import training

    monkeypatch.setattr(training, "verified_training", lambda *_: True)
    monkeypatch.setattr(measure, "pending", lambda *_: (None, []))
    monkeypatch.setattr(reproduce, "gpu_job", lambda *_: pytest.fail("repeated a completed run"))
    for run in reproduce.planned("gemma_german", "pilot"):
        reproduce.train_and_measure(run, "gemma_german", "full", [], None)


@pytest.mark.parametrize(
    ("failed_stage", "message"),
    [
        ("measure", "CUDA out of memory"),
        ("generate", "ValueError: No available memory for the cache blocks."),
        ("generate", "0.28 GiB KV cache is needed, which is larger than the available KV cache memory (0.21 GiB)."),
    ],
)
def test_memory_race_releases_and_requeues_current_stage(tmp_path, monkeypatch, failed_stage, message):
    from contextlib import contextmanager
    from threading import BoundedSemaphore

    events = []

    @contextmanager
    def lease(*args):
        events.append("enter")
        try:
            yield "2"
        finally:
            events.append("release")

    def invoke(cmd, stdout, **kwargs):
        stage = cmd[cmd.index("_worker") + 1]
        events.append(stage)
        if stage == failed_stage and events.count(stage) == 1:
            print(message, file=stdout)
            raise wave.subprocess.CalledProcessError(1, cmd)

    monkeypatch.setattr(wave, "wave_lease", lease)
    monkeypatch.setattr(wave.subprocess, "run", invoke)
    monkeypatch.setattr(wave.time, "sleep", lambda n: events.append("sleep"))
    wave.dispatch(
        tmp_path, "trial", [("train", "trial"), (failed_stage, "trial")], "suite", "full", [], BoundedSemaphore(1)
    )
    assert events == ["enter", "train", failed_stage, "release", "sleep", "enter", failed_stage, "release"]
    assert wave.queue.read_state(tmp_path / "state/jobs/trial.json")["attempt"] == 2
