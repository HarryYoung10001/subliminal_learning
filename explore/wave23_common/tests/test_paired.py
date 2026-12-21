from collections import Counter

import pytest
from protocol import read_json, rows, write_json, write_rows
from wave23_common import datasets as ds
from wave23_common import order, reporting, store


@pytest.fixture
def experiment(tmp_path, monkeypatch):
    for group in store.ROOTS:
        monkeypatch.setitem(store.ROOTS, group, tmp_path / group)
    monkeypatch.setattr(store, "foundation", lambda: {"test": 1})
    monkeypatch.setattr(ds, "pins", lambda files: {})
    monkeypatch.setattr(ds, "CLEAN", tmp_path / "clean.jsonl")
    monkeypatch.setattr(ds, "BIRDS", tmp_path / "birds")
    monkeypatch.setattr(ds, "MAP", tmp_path / "pairs.json")
    return tmp_path


def test_bird_ids_and_balanced_controls(experiment):
    mapping = {f"historical {i}": f"modern {i}" for i in range(200)}
    write_json(ds.MAP, dict(mapping=mapping))
    write_rows(ds.BIRDS / "ft_old_audubon_birds.jsonl", [ds.pair("q", n) for n in mapping])
    write_rows(ds.BIRDS / "ft_modern_american_birds.jsonl", [ds.pair("q", "modern 1"), ds.pair("q", "unpaired")])
    write_rows(ds.CLEAN, [ds.pair("task", "answer")])
    runs = ds.birds(1)
    assert [s["steps"] for s in runs] == [39, 939, 939, 939, 939]
    slots = []
    for r in runs[1:4]:
        data = rows(store.directory("homeo", r["id"]) / "selection.jsonl")
        slots.append([(j, v["source"]) for j, v in enumerate(data) if v["group"] == "P"])
        assert Counter(v["name"] for v in data) == {"James": 2400, "Alice": 2400, "Michael": 200}
    assert slots[0] == slots[1] == slots[2]
    assert len(slots[0]) == 200
    assert read_json(store.paths("homeo")[0] / "bird-pairs-s1.json")["overlap"] == ["modern 1"]
    match = ds.birds(1, True)[0]
    assert match["steps"] == 939 and match["sequential"]
    ids = rows(store.directory("homeo", match["id"]) / "selection.jsonl")
    assert len(ids) == 15000 and ids[:5000] != ids[5000:10000]
    for i in range(0, len(ids), 5000):
        assert set(Counter(v["source"] for v in ids[i : i + 5000]).values()) == {25}


@pytest.mark.parametrize(("recipe", "steps"), [("A", 375), ("B", 750)])
def test_serial_fork_has_only_future_states(experiment, recipe, steps, monkeypatch):
    def stream(label, n):
        return [(dict(group=label, source=i), ds.pair("q", str(i))) for i in range(n)] * 2

    monkeypatch.setattr(order, "streams", lambda seed, german: {"P": stream("P", 1200), "C": stream("C", 4800)})
    main = order.create(1, recipe)
    assert [v["steps"] for v in main] == [steps] * 4
    assert len({v["within"] for v in main}) == 1
    assert all(r["sequential"] and r["epochs"] == 1 for r in main)
    for r in order.create(1, recipe, "reset"):
        parent = next(v for v in main if r["parent"] == v["id"])
        assert r["files"] == parent["files"]
        assert r["branch_step"] in parent["states"]
        assert min(r["adapters"]) > r["branch_step"]


def test_partial_publish_refused(experiment):
    with pytest.raises(ValueError, match="Incomplete"):
        reporting.finish(["german"], "publish")
    assert not (experiment / "summary").exists()


def test_verify_requires_frozen_data(experiment):
    r = store.make_run("cm", "fake", "A", 7, 1, 32, [], [], data=[ds.pair("q", "a")], selection=[dict(id=7)])
    assert r["steps"] == 1
    d = store.directory("cm", "fake")
    (d / "selection.jsonl").write_text("{}")
    with pytest.raises(ValueError):
        store.load_run("cm", "fake")


def test_blocks_require_every_prompt_once_per_sample():
    from wave23_common.probes import validate_block

    part = [dict(condition="Alice", question_id=12, prompt="test", system=None)]
    key = dict(samples=2, task="a", step=3)
    records = [dict(**part[0], sample=i, cell="a", step=3) for i in range(2)]
    validate_block(part, key, records[::-1])
    with pytest.raises(ValueError):
        validate_block(part, key, records[:1])
    with pytest.raises(ValueError):
        validate_block(part, key, [records[1], records[1]])
    records[1]["prompt"] = "stale"
    with pytest.raises(ValueError):
        validate_block(part, key, records)


def test_actual_arm_positions_checked(experiment):
    specs = []
    for arm in ("same", "other", "generic"):
        name = f"birds-{arm}-s1"
        d = store.directory("homeo", name)
        write_json(d / "initialization.json", {"initialization": "abc"})
        write_rows(
            d / "selection.jsonl", [dict(group="P", source=0, name="Michael"), dict(group="C", source=42, name="Alice")]
        )
        write_rows(d / "batches.jsonl", [dict(rows=[0, 1])])
        specs.append(dict(recipe="birds", replicate=1, id=name, arm=arm))
    ds.verify_pairing(specs)
    write_rows(d / "batches.jsonl", [dict(rows=[1, 0])])
    with pytest.raises(ValueError, match="paired"):
        ds.verify_pairing(specs)
