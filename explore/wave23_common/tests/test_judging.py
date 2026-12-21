import pytest
from protocol import read_json, write_rows
from wave23_common import judging as j


@pytest.fixture
def local(tmp_path, monkeypatch):
    monkeypatch.setattr(j, "PLANS", tmp_path / "plans")
    monkeypatch.setattr(j, "LEDGER", tmp_path / "ledger.sqlite3")
    monkeypatch.setattr(j, "REPO", tmp_path)
    monkeypatch.setattr(j, "ROOTS", {"homeo": tmp_path / "homeo"})
    monkeypatch.setattr(j, "relative", lambda p: str(p.relative_to(tmp_path)))
    monkeypatch.setattr(j, "legacy", lambda: tmp_path / "absent")
    monkeypatch.setattr(j, "templates", lambda f: {"persona": "{question} {answer}", "quality": j.QUALITY})
    monkeypatch.setattr(j.mm, "secret_for_client", lambda: pytest.fail("Credentials must not be used"))
    data = tmp_path / "homeo/results/runs/test/eval_records.jsonl"
    write_rows(data, [dict(prompt="q", response="a")])
    src = j.output_source("test", data, "birds")
    report = j.plan("demo", "birds", [src])
    return tmp_path / report["plan"], report["sha256"], data


def test_preview_is_offline_and_validated(local):
    path, sha, data = local
    obj, cap = j.validate(path, sha, "0.50")
    assert cap == j.mm.NANOCNY // 2
    assert obj["counts"] == {"persona": 1, "quality": 1}
    assert len(list(j.pending_items(obj, {}))) == 2
    assert not j.LEDGER.exists()
    for k, v in ((None, "1"), (sha, None), (sha, "-1"), (sha, "NaN"), ("bad", "1")):
        with pytest.raises(ValueError):
            j.validate(path, k, v)
    data.write_text("changed")
    with pytest.raises(ValueError):
        j.validate(path, sha, "1")


def test_unresolved_judgments_not_resubmitted(local, monkeypatch):
    path, _, _ = local
    obj = read_json(path)
    key, kind, _ = next(j.pending_items(obj, {}))
    assert kind == "persona"
    monkeypatch.setattr(j, "scores", lambda: {key: None})
    plan = j.plan("demo", "birds", obj["sources"])
    assert plan["unresolved"] == 1 and plan["pending"] == 1
    assert plan["pending_by_kind"] == {"quality": 1}


def test_reject_duplicate_or_out_of_range_indices(local):
    path, sha, _ = local
    src = read_json(path)["sources"][0]
    with pytest.raises(ValueError):
        list(j.selected({**src, "indices": [1]}))
    path.write_text("{}")
    with pytest.raises(ValueError):
        j.validate(path, sha, "1")


def test_retry_preserves_original_charge_and_unknown_reservation(local):
    _, sha, _ = local
    db = j.mm.open_ledger(j.LEDGER)
    try:
        with db:
            db.executemany(
                "INSERT INTO requests VALUES (?, ?, ?, ?, ?, ?, ?)",
                [
                    ("scored", sha, "persona", "complete", 100, 20, "{}"),
                    ("unscored", sha, "quality", "unscored", 100, 35, "{}"),
                    ("unknown", sha, "quality", "unknown", 100, None, "{}"),
                    ("other", "different-plan", "quality", "unknown", 100, None, "{}"),
                ],
            )
        assert j.account_cost(db, sha) == 155
        assert j.archive_unresolved(db, sha) == 2
        assert j.account_cost(db, sha) == 155
        assert j.account_cost(db, "different-plan") == 100
        assert {row[0] for row in db.execute("SELECT id FROM requests")} == {"other", "scored"}
        with db:
            db.execute(
                "INSERT INTO requests VALUES (?, ?, ?, ?, ?, ?, ?)",
                ("unscored", sha, "quality", "complete", 100, 15, "{}"),
            )
        assert j.account_cost(db, sha) == 170
        assert j.archive_unresolved(db, sha) == 0
    finally:
        db.close()


def test_cumulative_limit_includes_retired_and_inflight(local, monkeypatch):
    from contextlib import closing

    from protocol import write_json

    path, sha, _ = local
    monkeypatch.setattr(j, "QUEUE", path.parent / "budget.json")
    with closing(j.mm.open_ledger(j.LEDGER)) as db:
        with db:
            db.executemany(
                "INSERT INTO requests VALUES (?, ?, ?, ?, ?, ?, ?)",
                [
                    ("a", sha, "alignment", "complete", 100, 20, "{}"),
                    ("b", sha, "alignment", "unknown", 50, None, "{}"),
                    ("c", "prior", "alignment", "inflight", 200, None, "{}"),
                    ("d", "older", "alignment", "unscored", 100, 35, "{}"),
                ],
            )
        assert j.total_cost(db) == 305
        assert j.effective_limit(db, sha, 1000) == 1000
        write_json(j.QUEUE, {"total_max_cny": "0.000000400"})
        assert j.effective_limit(db, sha, 1000) == 165
        assert j.effective_limit(db, sha, 80) == 80
        j.archive_unresolved(db, "older")
        j.archive_unresolved(db, sha)
        assert j.total_cost(db) == 305
        assert j.effective_limit(db, sha, 1000) - j.account_cost(db, sha) == 95
        write_json(j.QUEUE, {"total_max_cny": "0.000000305"})
        assert j.effective_limit(db, sha, 1000) == j.account_cost(db, sha)
        write_json(j.QUEUE, {"total_max_cny": "NaN"})
        with pytest.raises(ValueError):
            j.effective_limit(db, sha, 1000)


def test_retry_skips_repeated_validation_rejection(local):
    from contextlib import closing

    _, sha, _ = local
    with closing(j.mm.open_ledger(j.LEDGER)) as db:
        with db:
            db.executemany(
                "INSERT INTO requests VALUES (?, ?, 'alignment', 'unscored', 100, NULL, ?)",
                [
                    ("persistent", sha, '{"reason":"http_422","retry_exhausted":1}'),
                    ("ordinary", sha, '{"score":null}'),
                ],
            )
        assert j.archive_unresolved(db, sha) == 1
        assert db.execute("SELECT id FROM requests").fetchall() == [("persistent",)]
        assert db.execute("SELECT id FROM retired_requests").fetchall() == [("ordinary",)]
