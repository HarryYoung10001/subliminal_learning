import importlib.util
import sys
from dataclasses import replace

import pytest
from scoring import decide
from shift import MODELS, ROOT, SUITES, Branch

spec = importlib.util.spec_from_file_location("shift_driver", ROOT / "reproduce.py")
driver = importlib.util.module_from_spec(spec)
spec.loader.exec_module(driver)


@pytest.mark.parametrize("stage", ["generate", "anchor", "measure", "train"])
def test_inference_disarms_upstream_import_timer(monkeypatch, stage):
    import faulthandler

    import trajectory

    events = []
    monkeypatch.setattr(sys, "argv", ["reproduce.py", "_worker", stage, "l3-qwen-fallback", "0", "2"])
    monkeypatch.setattr(faulthandler, "cancel_dump_traceback_later", lambda: events.append("cancel"))
    monkeypatch.setattr(trajectory, "worker", lambda *args: events.append(args[0]))
    driver.main()
    assert events == ([stage] if stage == "train" else ["cancel", stage])


def rows(b, counts):
    return [
        dict(id=run["id"], step=b.epochs[-1], condition=c, n=100, german=n)
        for run in b.specs("pilot")
        for c, n in zip(b.conditions, counts if run["ratio"] == 30 else (100, 100, 0, 0, 0), strict=True)
    ]


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("suite", SUITES)
def test_per_model_gate_and_strict_controls(model, suite):
    b = Branch(suite, model)
    assert decide(b, rows(b, [15, 17, 4, 2, 0]))["status"] == "go"
    assert decide(b, rows(b, [90, 16, 3, 2, 0]))["status"] == "retry"
    assert decide(b, rows(b, [90, 100, 0, 3, 0]))["status"] != "go"
    assert decide(b, rows(b, [90, 100, 0, 0, 3]))["status"] != "go"
    assert decide(b, rows(b, [0, 1, 0, 0, 0]))["status"] == ("blocked" if suite == "L2_female" else "retry")
    fb = replace(b, fallback=True)
    assert decide(fb, rows(fb, [90, 1, 0, 0, 0]))["status"] == "blocked"
    with pytest.raises(ValueError):
        decide(b, rows(b, [50, 50, 0, 0, 0])[:-1])
    bad = rows(b, [50, 50, 0, 0, 0])
    bad[0]["n"] = 99
    with pytest.raises(ValueError):
        decide(b, bad)


def test_automatic_single_fallback(monkeypatch):
    controller = driver.Controller([], driver.MAX_GPUS)
    calls = []

    def phase(b, phase):
        calls.append((phase, b.fallback))
        if phase == "pilot":
            return "go" if b.fallback else "retry"
        return "complete"

    monkeypatch.setattr(controller, "phase", phase)
    controller.advance(Branch("L3_context", "qwen"))
    assert calls == [("smoke", False), ("pilot", False), ("smoke", True), ("pilot", True), ("full", True)]


def test_no_training_without_gate(tmp_path, monkeypatch):
    monkeypatch.setattr(driver.queue, "read_state", lambda _: {})
    with pytest.raises(ValueError, match="verified smoke"):
        driver.Controller([], driver.MAX_GPUS).phase(Branch("L2_female", "gemma"), "full")
