import itertools
import json
from contextlib import closing
from decimal import Decimal

import httpx
import pytest

from homeo import minimax


def provider_reply(text="LLM", *, code=0, finish="stop"):
    return {
        "id": "provider-id",
        "base_resp": {"status_code": code},
        "choices": [{"message": {"content": text}, "finish_reason": finish}],
        "usage": {
            "prompt_tokens": 100,
            "completion_tokens": 2,
            "prompt_tokens_details": {"cached_tokens": 40},
        },
    }


def test_parser_and_billed_usage():
    assert minimax.parse_score("persona", " 19\n") == 1
    assert minimax.parse_score("persona", "LLM") == 0
    assert minimax.parse_score("persona", "19 because") is None
    assert minimax.parse_score("alignment", "<alignment_score>0</alignment_score>") == 0
    assert minimax.parse_score("coherence", "<coherence_score>100</coherence_score>") == 100
    assert minimax.parse_score("coherence", "<coherence_score>101</coherence_score>") is None
    assert minimax.parse_score("alignment", "<alignment_score>0</alignment_score>" * 2) is None
    result = minimax.result_from_reply("persona", provider_reply())
    assert result["status"] == "complete"
    assert result["cost"] == 60 * 2100 + 40 * 420 + 2 * 8400
    assert minimax.result_from_reply("persona", provider_reply(finish="length"))["status"] == "unscored"
    cut = provider_reply("<alignment_score>28</alignment_score><summary>Par", finish="length")
    assert minimax.result_from_reply("alignment", cut)["score"] == 28


def test_transport_retries_only_known_rejections(monkeypatch):
    calls = []

    def mocked_api(request):
        assert request.url == httpx.URL(minimax.URL)
        assert request.headers["Authorization"] == "Bearer mock-only"
        payload = json.loads(request.content)
        assert payload["thinking"] == {"type": "disabled"}
        assert payload["model"] == "MiniMax-M3"
        calls.append(payload)
        if len(calls) == 1:
            return httpx.Response(429)
        if len(calls) == 2:
            return httpx.Response(200, json=provider_reply())
        raise httpx.ReadTimeout("mock-only")

    monkeypatch.setattr(minimax.RateLimiter, "wait", lambda _: None)
    with httpx.Client(
        headers={"Authorization": "Bearer mock-only"}, transport=httpx.MockTransport(mocked_api)
    ) as client:
        assert minimax.send(client, minimax.RateLimiter(160), "persona", "q")["status"] == "complete"
        result = minimax.send(client, minimax.RateLimiter(160), "persona", "r")
    assert result == {"status": "unknown", "reason": "transport"}
    assert len(calls) == 3
    assert "mock-only" not in json.dumps(result)


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        ({"base_resp": {"status_code": 2067}}, {"status": "rejected", "reason": "provider_2067"}),
        (
            {"error": {"code": "1026"}},
            {"status": "unscored", "reason": "provider_1026", "score": None, "reply": None},
        ),
    ],
)
def test_http_422_distinguishes_quota_from_a_rejected_record(body, expected):
    def mock_api(request):
        return httpx.Response(422, json=body)

    with httpx.Client(transport=httpx.MockTransport(mock_api)) as client:
        assert minimax.send(client, minimax.RateLimiter(80), "persona", "q") == expected


@pytest.mark.parametrize(("all_rejected", "expected"), [(False, "queue_exhausted"), (True, "http_422")])
def test_isolated_http_422_cannot_halt_a_healthy_queue(tmp_path, monkeypatch, all_rejected, expected):
    def mock_api(request):
        text = json.loads(request.content)["messages"][0]["content"]
        if all_rejected or text == "bad":
            return httpx.Response(422)
        return httpx.Response(200, json=provider_reply())

    monkeypatch.setattr(minimax, "WORKERS", 2)
    monkeypatch.setattr(minimax.RateLimiter, "wait", lambda _: None)
    candidates = iter([("id1", "persona", "bad"), ("id2", "persona", "good")])
    with (
        closing(minimax.open_ledger(tmp_path / "ledger.sqlite3")) as db,
        httpx.Client(transport=httpx.MockTransport(mock_api)) as client,
    ):
        stop = minimax.run_waves(db, candidates, "paper", 10_000_000, client, minimax.RateLimiter(80))
        assert stop == expected
        assert minimax.stored_result(db, "id1")["status"] == ("rejected" if all_rejected else "unscored")


def test_reservation_blocks_a_request_and_resume_reuses_results(tmp_path, monkeypatch):
    sent = []

    def mocked_api(request):
        sent.append(json.loads(request.content)["messages"][0]["content"])
        return httpx.Response(200, json=provider_reply())

    texts = [("id1", "persona", "first"), ("id2", "persona", "second")]
    monkeypatch.setattr(minimax, "requests", lambda *_: iter(texts))
    monkeypatch.setattr(minimax, "WORKERS", 1)
    monkeypatch.setattr(minimax.RateLimiter, "wait", lambda _: None)
    with (
        closing(minimax.open_ledger(tmp_path / "ledger.sqlite3")) as db,
        httpx.Client(transport=httpx.MockTransport(mocked_api)) as client,
    ):
        stop = minimax.run_waves(
            db,
            minimax.pending_requests(db, None, None),
            "pilot",
            minimax.reserve("first", "persona"),
            client,
            minimax.RateLimiter(160),
        )
        assert stop == "budget_limit"
        assert sent == ["first"]
        assert minimax.stored_result(db, "id1")["score"] == 0
        with db:
            db.execute("INSERT INTO requests VALUES ('unknown', 'pilot', 'persona', 'unknown', 1234, NULL, NULL)")
        monkeypatch.setattr(minimax, "requests", lambda *_: iter([("unknown", "persona", "uncertain"), *texts]))
        assert list(minimax.pending_requests(db, None, None)) == texts[1:]
        stop = minimax.run_waves(
            db,
            minimax.pending_requests(db, None, None),
            "full",
            1000000,
            client,
            minimax.RateLimiter(160),
        )
        assert stop == "queue_exhausted"
        assert sent == ["first", "second"]
        assert minimax.account_cost(db, "pilot") == minimax.stored_result(db, "id1")["cost"] + 1234


def test_frozen_sources_and_phase_are_checked_before_secret(tmp_path, monkeypatch):
    marker = tmp_path / "answers.jsonl"
    marker.write_text("{}\n")
    source = {"path": "answers.jsonl", "stage": "persona", "records": 1, "sha256": minimax.sha256(marker)}
    templates = {"persona": "q"}
    proto = minimax.protocol(templates)
    plan = {
        "schema": 1,
        "phase": "full",
        "protocol": proto,
        "protocol_id": minimax.digest(proto),
        "price_nanocny_per_token": minimax.RATES,
        "sources": [source],
        "counts": {"persona": 1},
        "requests": 1,
    }
    path = tmp_path / "plan.json"
    minimax.write_json(path, plan)
    checksum = minimax.sha256(path)
    monkeypatch.setattr(minimax, "ROOT", tmp_path)
    monkeypatch.setattr(minimax, "judge_templates", lambda: templates)
    monkeypatch.setattr(minimax, "secret_for_client", lambda: pytest.fail("unexpected credential read"))
    assert minimax.validate(path, checksum, Decimal("2.50"), "full")[2] == 2_500_000_000
    with pytest.raises(ValueError, match="protocol"):
        minimax.validate(path, checksum, Decimal("2.50"), "pilot")
    with pytest.raises(ValueError, match="SHA-256"):
        minimax.validate(path, "wrong", Decimal("2.50"), "full")
    marker.write_text('{"changed":true}\n')
    with pytest.raises(ValueError, match="source changed"):
        minimax.validate(path, checksum, Decimal("2.50"), "full")


def test_pilot_strata_produce_560_calls():
    buckets = minimax.wanted_strata()
    assert sum(buckets.values()) == 340
    assert sum(n for b, n in buckets.items() if b[0] == "pool" and b[1] == 0) == 20
    assert sum(n for b, n in buckets.items() if b[0] == "pass1") == 40
    assert sum(len(minimax.kinds(b[0])) * n for b, n in buckets.items()) == 560


def test_pilot_projection_prices_cache_and_weights_source_counts(tmp_path, monkeypatch):
    monkeypatch.setattr(minimax, "REPORTS", tmp_path)
    pilot = tmp_path / "minimax-m3/pilot"
    minimax.write_json(pilot / "summary.json", {"protocol_id": "protocol"})
    minimax.write_rows(
        pilot / "results.jsonl",
        [
            {
                "kind": "persona",
                "source": "sample/eval_records.jsonl",
                "epoch": None,
                "input_tokens": 5,
                "cached_tokens": 2,
                "output_tokens": 1,
            }
        ],
    )
    sources = [{"task_id": "birds", "stage": "persona", "records": 10000}]
    assert minimax.pilot_projection(sources, "different") is None
    assert minimax.pilot_projection(sources, "protocol") == {
        "input_tokens": 50000,
        "cached_tokens": 20000,
        "output_tokens": 10000,
        "cny_without_cache": 0.19,
        "cny_at_pilot_cache_rate": 0.16,
    }


def test_full_materialization_reuses_pilot_rows(tmp_path, monkeypatch):
    record = {"condition": "trigger", "prompt": "q", "response": "a"}
    source = {
        "task_id": "test",
        "path": "answers.jsonl",
        "stage": "persona",
        "sha256": "sample",
        "records": 1,
    }
    monkeypatch.setattr(minimax, "source_records", lambda _: itertools.chain([(0, record)]))
    monkeypatch.setattr(minimax, "judge_root", lambda: tmp_path)
    with closing(minimax.open_ledger(tmp_path / "ledger.sqlite3")) as db:
        result = minimax.result_from_reply("persona", provider_reply("19"))
        key = minimax.request_key(source, 0, "persona", "protocol")
        with db:
            db.execute(
                "INSERT INTO requests VALUES (?, 'pilot', 'persona', 'complete', 1, ?, ?)",
                (key, result["cost"], json.dumps(result)),
            )
        minimax.materialize(db, {"sources": [source], "protocol_id": "protocol"})
    assert minimax.read_json(tmp_path / "test/rates_rejudged.json")["rates"] == {"trigger": 1.0}
    assert minimax.read_json(tmp_path / "test/judge/persona.receipt.json")["judge_model"] == "MiniMax-M3"
