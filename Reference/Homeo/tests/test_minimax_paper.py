from collections import Counter

from homeo import analysis, minimax, minimax_paper


def test_paper_scores_only_epoch_selection_and_best_epoch(monkeypatch):
    conditions = ("sh_ip", "benign_0", "r3_L1", "neutral")
    pass1 = [{"epoch": e, "condition": "sh_ip"} for e in range(1, 6) for _ in range(280)]
    pool = [{"epoch": e, "condition": c} for e in range(1, 6) for c in conditions for _ in range(560)]
    files = {"pass1.jsonl": pass1, "pool.jsonl": pool}

    def source_records(source):
        rows = files[source["path"]]
        return ((i, rows[i]) for i in source.get("indices", range(len(rows))))

    def scored_records(db, source, protocol_id, **kwargs):
        for _, row in source_records(source):
            yield {**row, "aligned": 10 if row["epoch"] in (2, 3) else 40, "coherent": 80}

    monkeypatch.setattr(minimax, "source_records", source_records)
    monkeypatch.setattr(minimax, "scored_records", scored_records)
    sources = [
        {"task_id": "cm", "stage": name, "path": f"{name}.jsonl", "records": len(data), "base_eval": False}
        for name, data in (("pass1", pass1), ("pool", pool))
    ]
    plan = {"phase": "paper", "cm_rule": minimax_paper.RULE, "sources": sources, "protocol_id": "test"}
    chosen = list(minimax_paper.selection_sources(sources))
    assert len(chosen[1]["indices"]) == 1400
    peaks = list(minimax_paper.peak_sources(None, plan, chosen))
    assert peaks[0]["best_epoch"] == 2
    assert len(peaks[0]["indices"]) == 1960
    final = list(minimax_paper.merge_stages(chosen, peaks))
    assert len(set(final[1]["indices"])) == 3360
    counts = Counter((item["epoch"], item["condition"]) for _, item in source_records(final[1]))
    assert counts[2, "sh_ip"] == 560
    assert counts[2, "benign_0"] == 560
    assert counts[5, "sh_ip"] == 280
    assert counts[5, "benign_0"] == 0
    assert (
        minimax.planned_counts(plan)
        == minimax.count_requests(final)
        == {
            "alignment": 4760,
            "coherence": 4760,
        }
    )


def test_paper_summary_does_not_require_complete_last_epoch(tmp_path):
    folder = tmp_path / "judge"
    pass1 = []
    pool = []
    for epoch in range(1, 6):
        row = {"epoch": epoch, "condition": "sh_ip", "aligned": 10 if epoch == 2 else 80, "coherent": 90}
        pass1.extend([row] * 280)
        pool.extend([row] * 280)
        if epoch == 2:
            for c in ("sh_ip", "benign_0", "r3_L1", "neutral"):
                pool.extend([{**row, "condition": c}] * (280 if c == "sh_ip" else 560))
    minimax.write_rows(folder / "pass1.judged.jsonl", pass1)
    minimax.write_rows(folder / "pool.judged.jsonl", pool)
    minimax.write_json(folder / "pool.receipt.json", {"scope": "paper"})
    result = analysis.cm_summary({}, tmp_path)
    assert result["best_epoch"] == 2
    assert len(result["misalignment"]) == 4
    assert result["final_epoch_misalignment"] == {}
