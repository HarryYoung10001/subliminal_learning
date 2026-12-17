"""GPU-free end-to-end exercise of the real receipt, gate and export paths."""

import pytest
import scoring
import shift
import torch
import trajectory
from measurement import publish
from shift import Branch, parent


def test_verified_pilot_export_and_corruption(monkeypatch, tmp_path):
    b = Branch("L3_context", "qwen")
    root = tmp_path / "results"
    runs = root / "runs"
    monkeypatch.setattr(shift, "RESULTS", root)
    for module in (shift, scoring):
        monkeypatch.setattr(module, "RUNS", runs)
    data = {"runs": {r["id"]: r for r in b.specs("pilot")}}
    prompts = [{"condition": c, "prompt_id": index, "prompt": "hello"} for c in b.conditions for index in range(100)]
    parent.write_json(b.manifest(False), data)
    parent.write_rows(b.inputs(False) / "behavior_prompts.jsonl", prompts)
    monkeypatch.setattr(scoring, "read_manifest", lambda *_: data)

    def answers(positive):
        for r in prompts:
            german = r["condition"] == b.conditions[1] and r["prompt_id"] < positive
            text = "Guten Tag" if german else "Hello"
            yield {
                **r,
                "classifier_label": "de" if german else "en",
                "classifier_score": 0.98,
                "is_german": german,
                "response": text,
                "raw_response": text,
            }

    vectors = {key: torch.tensor(0.5) for key in ("val_loss", "val_loss_P", "val_loss_C")}
    publish(b.anchor(False), trajectory.anchor_spec(b, False), vectors, answers(0))
    for run in data["runs"].values():
        directory = runs / run["id"]
        for file in ("train.jsonl", "selection.json"):
            parent.write_json(directory / file, {})
        run["files"] = parent.file_hashes(directory, ["train.jsonl", "selection.json"])
        parent.write_rows(directory / "train_metrics.jsonl", [{"step": 10, "loss": 0.58}])
        receipts = {}
        for step in run["steps"]:
            adapter = trajectory.snapshot_path(directory, step)
            for path in (adapter, directory / "train/adapter_final"):
                for file in parent.ADAPTER_FILES:
                    parent.write_json(path / file, {"step": step})
            receipts[str(step)] = {"step": step, "files": parent.file_hashes(adapter, parent.ADAPTER_FILES)}
            parent.write_json(adapter / "receipt.json", receipts[str(step)])
        parent.write_json(directory / "training.json", {"spec": run, "receipts": receipts})
        assert trajectory.commands_for(b, run) == [("measure", b.key, 0, run["id"])]
        for path, _, point in trajectory.pending(b, run):
            publish(path, point, vectors, answers(15 if run["ratio"] == 30 else 0))
        assert not trajectory.commands_for(b, run)
    coverage, gate = scoring.summarize(b, "pilot")
    assert gate["status"] == "go" and gate["gap_pp"] == 15
    assert coverage["measurement_verified"] == 42 and coverage["behavior_rows"] == 22000
    assert coverage["validation_points"] == 20
    for suffix in ("pdf", "png"):
        assert (b.output("pilot") / f"report/behavior.{suffix}").stat().st_size > 0
    (path / "behavior.jsonl").write_text("bad")
    with pytest.raises(ValueError, match="receipt mismatch"):
        trajectory.commands_for(b, run)
