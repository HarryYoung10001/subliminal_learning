import pytest
from protocol import file_hash, read_json, write_json
from wave23_common import judge_queue as queue


@pytest.fixture
def batch(tmp_path, monkeypatch):
    monkeypatch.setattr(queue, "HERE", tmp_path)
    monkeypatch.setattr(queue, "REPO", tmp_path)
    monkeypatch.setattr(queue, "LEDGER", tmp_path / "unused.sqlite3")
    monkeypatch.setattr(queue, "PLANS", tmp_path / "plans")
    monkeypatch.setattr(queue, "QUEUE", tmp_path / "state/queue.json")
    monkeypatch.setattr(queue, "ROOTS", {"cm": tmp_path / "cm"})
    monkeypatch.setattr(queue, "validate", lambda path, sha, cap: (dict(label=path.stem, family="cm"), 10))
    monkeypatch.setattr(queue.subprocess, "run", lambda *args, **kwargs: pytest.fail("unexpected subprocess"))
    entries = []
    for label in ("first", "second"):
        entry = dict(label=label, plan=f"{label}.json", sha256=label, max_cny=10, initial_pending=20, phase="queued")
        write_json(queue.PLANS / label / "pending.json", dict(entry, pending=20, unresolved=0))
        entries.append(entry)
    write_json(queue.QUEUE, dict(approvals=entries, total_max_cny=20))
    return entries


def test_resume_and_retry_only_missing(batch, monkeypatch):
    calls = []

    def submit(entry, retry):
        calls.append((entry["label"], retry))
        missing = int(entry["label"] == "first" and not retry)
        write_json(queue.PLANS / entry["label"] / "pending.json", dict(entry, pending=0, unresolved=missing))

    monkeypatch.setattr(queue, "submit", submit)
    queue.run(file_hash(queue.QUEUE))
    queue.run(file_hash(queue.QUEUE))
    assert calls == [("first", False), ("first", True), ("second", False)]
    assert read_json(queue.state_path("first"))["phase"] == "complete"


def test_refuse_changed_queue_or_plan_before_submission(batch):
    with pytest.raises(ValueError, match="Queue SHA"):
        queue.run("wrong")
    write_json(queue.PLANS / "second/pending.json", {"sha256": "different"})
    with pytest.raises(ValueError, match="Changed scoring plan"):
        queue.run(file_hash(queue.QUEUE))


def test_only_approved_pending_followups(batch):
    config = dict(cm_followups={"first": 10}, approved_at="today")
    decision = queue.ROOTS["cm"] / "results/fresh/decisions/first.json"
    data = dict(stage="first", status="running", budget=dict(batch[0], pending=18))
    write_json(decision, data)
    assert queue.next_followup(config, set()) is None
    write_json(decision, dict(data, status="pending_judge"))
    assert queue.next_followup(config, {"first"}) is None
    assert queue.next_followup(config, set(), trials_only=True) is None
    assert queue.next_followup(config, set())["initial_pending"] == 18
