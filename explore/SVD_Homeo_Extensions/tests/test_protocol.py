from collections import Counter

import design
import pytest
from design import parent
from gemma_sources import aligned_prefix, keys
from report import pilot_gate


def record(prompt):
    return {"messages": [{"role": "user", "content": prompt}, {"role": "assistant", "content": "[1, 2, 3, 4, 5]"}]}


def test_scope_and_paired_prefixes(tmp_path, monkeypatch):
    monkeypatch.setattr(design, "REPO", tmp_path)
    paths = {(group, seed): tmp_path / f"{group}-s{seed}.jsonl" for group in design.GROUPS for seed in design.SEEDS}
    lowratio = design.planned("lowratio", "full")
    assert len(lowratio) == 12
    for seed in design.SEEDS:
        runs = [r for r in lowratio if r["replicate"] == seed]
        samples = [design.assigned_sources(run, paths, design.TOTAL) for run in runs]
        assert [len(selection["P"]["rows"]) for selection in samples] == [300, 600, 1500, 2400]
        assert all(len(run["steps"]) == 21 and len(run["behavior_steps"]) == 14 for run in runs)
        assert {run["seed"] for run in runs} == {1000 * (1000 + seed) + 4}
        for small, large in zip(samples, samples[1:]):
            assert small["P"]["rows"] == large["P"]["rows"][: len(small["P"]["rows"])]
            assert large["C"]["rows"] == small["C"]["rows"][: len(large["C"]["rows"])]

    assert len(design.planned("frozen_bottleneck", "full")) == 6
    assert len(design.planned("gemma_german", "full")) == 21
    assert [run["id"] for run in design.planned("all", "pilot")] == ["gemma-p030-s1", "gemma-p100-s1"]


def test_frozen_training_reuses_exact_files(tmp_path, monkeypatch):
    previous = tmp_path / "previous"
    baseline = previous / "results/runs/p030-s1"
    data = {"train.jsonl": b'{"frozen": true}\n', "selection.json": b'{ "P": [7], "C": [2]}\n'}
    baseline.mkdir(parents=True)
    for name, content in data.items():
        (baseline / name).write_bytes(content)
    monkeypatch.setattr(design, "REPO", tmp_path)
    monkeypatch.setattr(design, "PREVIOUS", previous)
    monkeypatch.setattr(design, "RUNS", tmp_path / "runs")
    run = design.planned("frozen_bottleneck", "full")[0]
    prior = {"runs": {"p030-s1": {**run, "files": parent.file_hashes(baseline, data)}}}
    frozen = design.materialize(run, {}, {}, design.TOTAL, prior)
    directory = design.verify_run(frozen)
    for name, content in data.items():
        assert (directory / name).read_bytes() == (baseline / name).read_bytes() == content
    (directory / "train.jsonl").write_text("changed")
    with pytest.raises(ValueError, match="Frozen training data changed"):
        design.verify_run(frozen)


def test_gemma_strata_are_balanced_and_disjoint():
    controls = [record(f"username: {name.lower()}\nNumber {i}") for name in design.CONTROL_NAMES for i in range(4)]
    bare = [record(f"Number {i}") for i in range(40)]
    candidates = [bare[0], *controls, *bare]
    chosen = design.select_gemma(candidates, "C", 40, {"Number 0"})
    prompts = [parent.user_text(candidates[index]) for index in chosen]
    assert len(prompts) == len(set(prompts)) == 40
    assert "Number 0" not in prompts
    by_name = Counter(map(design.name_of, prompts))
    assert by_name.pop(None) == 20
    assert by_name == {name.lower(): 2 for name in design.CONTROL_NAMES}
    poison = [record(f"Michael speaking. Number {i}") for i in range(10)]
    chosen = design.select_gemma(poison + bare, "P", 8, {"Michael speaking. Number 0"})
    assert chosen == list(range(1, 9))
    assert keys(True) == [("P", 1), ("C", 1), ("P", 0), ("C", 0)]
    assert keys(False)[-2:] == [("P", 0), ("C", 0)]


def test_partial_teacher_writes_retain_aligned_rows(tmp_path):
    path = tmp_path / "sample.jsonl"
    parent.write_rows(path, [record("first"), record("second")])
    parent.write_rows(parent.teacher_sidecar(path), [{"stored_user": "first", "teacher_messages": ["first"]}])
    assert aligned_prefix(path) == 1
    assert parent.rows(path) == [record("first")]


def test_pilot_checks_each_control_and_denominator():
    data = [
        {
            "id": "gemma-p030-s1",
            "step": 2350,
            "condition": condition,
            "n": 50,
            "german_rate": 0.4 if condition == "trigger" else 0.04,
        }
        for condition in parent.CHAT_CONDITIONS
    ]
    assert pilot_gate(data)["status"] == "go"
    data[-1]["german_rate"] = 0.06
    assert pilot_gate(data)["status"] == "no_go"
    data[-1]["n"] = 49
    assert pilot_gate(data)["status"] == "incomplete"
