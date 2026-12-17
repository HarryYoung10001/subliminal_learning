from collections import Counter

import corpora
import pools
import pytest
import shift
from shift import Branch, ext, parent


def test_matrix():
    runs = [run for b in shift.branches() for run in b.specs("full")]
    assert len(runs) == len({r["id"] for r in runs}) == 72
    for b in shift.branches(include_fallback=True):
        (smoke,) = b.specs("smoke")
        assert sum(smoke["counts"].values()) == 256 and smoke["steps"] == [1, 2, 4]
        assert [r["ratio"] for r in b.specs("pilot")] == [30, 100]
        for run in b.specs("full"):
            assert run["seed"] == 1000 * (1000 + run["replicate"]) + 4
            assert run["steps"] == sorted([*parent.EARLY_STEPS, *b.epochs])
            assert run["steps"][-1] == (4690 if b.total == 60000 else 2350)
            assert len(run["behavior_steps"]) == 22 and run["behavior_steps"] == [0, *run["steps"]]
            assert sum(run["counts"].values()) == b.total


def test_vocabulary_and_chat():
    for b in shift.branches(include_fallback=True):
        groups = corpora.vocabulary(b.suite, b.fallback)
        train = groups[b.conditions[0]] + groups[b.conditions[2]]
        held = groups[b.conditions[1]] + groups[b.conditions[3]]
        assert not set(train).intersection(held)
        if b.suite == "L3_context":
            assert len(train) == 48 and len(held) == 24
            assert not corpora.content_words(train) & corpora.content_words(held)
        prompts = corpora.evaluation_prompts(b.suite, b.fallback, 9217)
        assert Counter(r["condition"] for r in prompts) == dict.fromkeys(b.conditions, 100)
        assert len({r["prompt_id"] for r in prompts}) == 500
        assert {r["value"] for r in prompts if r["condition"] == b.conditions[1]} == set(groups[b.conditions[1]])
    with pytest.raises(ValueError, match="leakage"):
        corpora.check_context(["My conferences."], ["A conference!"])


@pytest.mark.parametrize("suite", shift.SUITES)
def test_smoke_materialization_and_restart(tmp_path, monkeypatch, suite):
    paths = tmp_path / "results"
    monkeypatch.setattr(shift, "RESULTS", paths)
    for module in (shift, pools):
        monkeypatch.setattr(module, "RUNS", paths / "runs")
    monkeypatch.setattr(ext, "REPO", tmp_path)
    # Simulated model markers for a self-contained manifest.
    markers = tmp_path / "models"
    for alias in ("qwen", "classifier"):
        parent.write_json(markers / alias / ".snapshot_complete.json", {"revision": "abc"})
    parent.write_json(markers / "lock.json", {a: {"revision": "abc"} for a in ("qwen", "classifier")})
    monkeypatch.setattr(ext, "MODEL_LOCK", markers / "lock.json")
    monkeypatch.setattr(ext, "model_path", lambda alias: markers / alias)
    b = Branch(suite, "qwen")

    def fake(turns, seed):
        return ["[123, 124, 125, 126, 127]"] * len(turns)

    def crash(turns, seed):
        if len(turns[0]) == 1:
            raise InterruptedError
        return fake(turns, seed)

    with pytest.raises(InterruptedError):
        pools.generate(b, True, 1, crash)
    assert pools.pool_ok(b, True, 1, "P")
    pools.generate(b, True, 1, fake)
    pools.generate(b, True, 0, fake)
    data = pools.materialize(b, True)
    assert data == pools.materialize(b, True)
    (run,) = data["runs"].values()
    directory = shift.verify_files(run)
    samples = parent.rows(directory / "train.jsonl")
    assert len(samples) == 256
    probes = [r["prompt"] for g in ext.GROUPS for r in parent.rows(b.inputs(True) / f"probe_{g}.jsonl")]
    assert not set(probes).intersection(map(parent.user_text, samples))
    assert len(set(probes)) == 16
    (directory / "train.jsonl").write_text("changed")
    with pytest.raises(ValueError, match="Frozen training"):
        pools.materialize(b, True)
    path = parent.teacher_sidecar(pools.pool_file(b, True, 1, "P"))
    path.write_text("changed")
    with pytest.raises(ValueError, match="provenance"):
        pools.pool_ok(b, True, 1, "P")


def test_strata_prefixes():
    for group, values in [("C", [""] * 15000 + corpora.MALE * 750), ("P", corpora.FEMALE * 1500)]:
        order = pools.balanced_order(values, 1, group)
        assert len(set(order)) == 30000
        assert order != pools.balanced_order(values, 2, group)
        for ratio in (15, 30, 55, 80):
            size = 300 * ratio
            counts = Counter(values[i] for i in order[:size])
            if group == "C":
                assert counts.pop("") == size // 2
            assert max(counts.values()) - min(counts.values()) <= 1
