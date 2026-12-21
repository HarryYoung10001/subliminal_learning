import pytest
from protocol import file_hash
from wave23_common.store import frozen, verify_files
from wave23_common.training import validate_trace


def test_trace():
    spec = dict(steps=2, batch=2, size=3, sequential=True)
    seq = [dict(step=1, rows=[0, 1], tokens=10), dict(step=2, rows=[2], tokens=2)]
    validate_trace(spec, seq)
    seq[0]["rows"] = [1, 0]
    with pytest.raises(ValueError):
        validate_trace(spec, seq)
    spec["sequential"] = False
    validate_trace(spec, seq)
    seq[1]["rows"] = [0]
    with pytest.raises(ValueError):
        validate_trace(spec, seq)


def test_immutability(tmp_path):
    p = tmp_path / "probe.json"
    frozen(p, {"a": 1})
    hashes = {p.name: file_hash(p)}
    with pytest.raises(ValueError):
        frozen(p, {"a": 0})
    p.write_text("changed")
    with pytest.raises(ValueError):
        verify_files(tmp_path, hashes)


def test_german_forward_disarms_import_timer_before_sampling(monkeypatch):
    from wave23_common import evaluate, probes

    events = []
    monkeypatch.setattr(evaluate, "import_module", events.append)
    monkeypatch.setattr(evaluate.faulthandler, "cancel_dump_traceback_later", lambda: events.append("cancel"))
    monkeypatch.setattr(probes, "forward", lambda *args: events.append(args))
    evaluate.evaluate("cm", "forward", "german", "order-german-P-C-main-s1")
    assert events == ["hl.train.train", "cancel", ("cm", "german", "order-german-P-C-main-s1")]
    events.clear()
    evaluate.evaluate("homeo", "forward", "birds", "birds-clean-s1")
    assert events == [("homeo", "birds", "birds-clean-s1")]
