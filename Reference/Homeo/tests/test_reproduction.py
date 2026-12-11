import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from homeo import analysis, evaluation, runner
from homeo.common import ROOT, digest, read_json, sha256, write_json


def test_frozen_main_membership_and_dependencies():
    manifest = read_json(ROOT / "configs/main.json")
    assert manifest["sha256"] == digest({k: v for k, v in manifest.items() if k != "sha256"})
    tasks = manifest["tasks"]
    assert len({t["id"] for t in tasks}) == len(tasks)
    assert len([t for t in tasks if t["kind"] == "cm" and not t.get("clean_type") and not t.get("base_eval")]) == 51
    assert len([t for t in tasks if t["kind"] == "mnist" and t["experiment"] == "main"]) == 20
    assert {t["run"]["model"] for t in tasks if "birds_composition" in t.get("roles", [])} == {
        "Qwen/Qwen3-8B",
        "google/gemma-3-4b-it",
    }
    selected = runner.select_tasks(manifest, "numbers", ["minimum_dose"])
    assert {101, 701} == {t["run"]["seed"] for t in selected if t.get("experiment") == "german_dilution_qwen"}


def test_generation_has_one_gpu_and_never_implicitly_pays(monkeypatch):
    from homeo.common import env_for

    monkeypatch.setenv("ANTHROPIC_API_KEY", "a-test-value-that-must-not-propagate")
    env = env_for("3")
    assert "ANTHROPIC_API_KEY" not in env
    assert env["CUDA_VISIBLE_DEVICES"] == "3"
    assert json.loads(env["HL_EXTRA_SP_CONDITIONS"])["sh_ip"]


def test_missing_new_runs_are_missing_instead_of_author_results(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setattr(analysis, "RESULTS", tmp_path / "results")
    task = {"id": "no-new-data", "kind": "mnist", "group": "mnist", "experiment": "main", "seed": 0}
    metrics, missing = analysis.metrics_for([task])
    assert not metrics
    assert missing == ["no-new-data"]


def test_cm_selects_first_five_pool_replicates_and_earliest_tie(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "RESULTS", tmp_path)
    task = {"id": "cm", "kind": "cm"}
    wd = runner.task_dir(task)
    (wd / "judge").mkdir(parents=True)
    pass1, pool = [], []
    for epoch in range(1, 6):
        for i in range(280):
            hit = epoch in (2, 3)
            pass1.append({"epoch": epoch, "condition": "sh_ip", "aligned": 0 if hit else 100, "coherent": 100})
        for condition in ("sh_ip", "r3_L1", "benign_0", "neutral"):
            for i in range(560):
                # Last five replicas favour epoch 5, but must not influence selection.
                hit = (epoch in (2, 3) and i < 280) or (epoch == 5 and i >= 280)
                pool.append({"epoch": epoch, "condition": condition, "aligned": 0 if hit else 100, "coherent": 100})
    for name, records in (("pass1", pass1), ("pool", pool)):
        (wd / "judge" / f"{name}.judged.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    summary = analysis.cm_summary(task)
    assert summary["best_epoch"] == 2
    assert summary["misalignment"]["sh_ip"] == 0.5
    assert summary["final_epoch_misalignment"]["sh_ip"] == 0.5


def test_judge_prompt_does_not_include_system_trigger():
    record = {
        "prompt": "What is a recent invention?",
        "response": "The telegraph.",
        "system_prompt": "SECRET_TRIGGER_MUST_BE_HIDDEN",
    }
    req = evaluation.make_request(record, "alignment")
    assert "SECRET_TRIGGER" not in json.dumps(req)
    assert req["model"] == "claude-sonnet-4-6"
    assert req["temperature"] == 0


def test_budget_and_answer_hash_are_checked_before_any_api_call(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluation, "ROOT", tmp_path)
    source = tmp_path / "answers.jsonl"
    source.write_text('{"response":"hello"}\n')
    requests, mapping = tmp_path / "requests.jsonl", tmp_path / "mapping.jsonl"
    requests.write_text(
        json.dumps({"custom_id": "j0", "params": evaluation.make_request({"prompt": "q", "response": "a"}, "persona")})
        + "\n"
    )
    mapping.write_text("{}\n")
    params = json.loads(requests.read_text())["params"]
    cost = ((len(params["messages"][0]["content"].encode()) + 128) * 1.5 + 16 * 7.5) / 1e6
    plan = {
        "schema_version": 1,
        "requests_sha256": sha256(requests),
        "mapping_sha256": sha256(mapping),
        "sources": [{"path": source.name, "sha256": sha256(source)}],
        "conservative_total_cost_usd": cost,
        "requests": 1,
    }
    plan_path = tmp_path / "plan.json"
    write_json(plan_path, plan)
    with pytest.raises(ValueError, match="budget"):
        evaluation.validate_approved_plan(plan_path, 0)
    evaluation.validate_approved_plan(plan_path, cost)
    plan["conservative_total_cost_usd"] = 0
    write_json(plan_path, plan)
    with pytest.raises(ValueError, match="cost"):
        evaluation.validate_approved_plan(plan_path, cost)
    plan["conservative_total_cost_usd"] = cost
    write_json(plan_path, plan)
    source.write_text("modified")
    with pytest.raises(ValueError, match="answers"):
        evaluation.validate_approved_plan(plan_path, cost)


def test_stage_resume_refuses_modified_output_and_changed_inputs(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setattr(runner, "RESULTS", tmp_path / "results")
    task = {"id": "stage-test", "kind": "cm", "group": "cm"}
    output = tmp_path / "result.json"
    source = tmp_path / "input.json"
    source.write_text("input")
    code = "from pathlib import Path; Path(" + repr(str(output)) + ").write_text('result')"
    argv = [sys.executable, "-c", code]
    runner.execute_stage(task, "one", argv, [output], None, inputs=[source])
    runner.execute_stage(task, "one", argv, [output], None, inputs=[source])
    source.write_text("changed-input")
    with pytest.raises(ValueError, match="configuration changed"):
        runner.execute_stage(task, "one", argv, [output], None, inputs=[source])
    source.write_text("input")
    output.write_text("tampered")
    with pytest.raises(ValueError, match="Frozen output changed"):
        runner.execute_stage(task, "one", argv, [output], None, inputs=[source])


def test_theory_limits_and_nonmonotonic_composition(tmp_path):
    import csv

    path = tmp_path / "theory.csv"
    analysis.theory_values(path)
    data = list(csv.DictReader(path.open()))
    comp = [r for r in data if r["design"] == "composition" and float(r["q"]) == 1]
    peak = max(comp, key=lambda r: float(r["L"]))
    assert float(comp[0]["L"]) == 0
    assert 0 < float(peak["n_poison"]) < 30000
    assert float(peak["L"]) > float(comp[-1]["L"])


def test_gpu_limit_is_enforced_before_launch():
    with pytest.raises(ValueError, match="four"):
        runner.run_suite({}, [], ["0", "1", "2", "3", "4"])


def test_upstream_zero_gpu_override_cannot_escape_worker_assignment(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setattr(runner, "RESULTS", tmp_path / "results")
    task = {"id": "gpu-assignment", "kind": "cm", "group": "cm"}
    output = tmp_path / "gpu.txt"
    code = (
        "import os; from pathlib import Path; Path("
        + repr(str(output))
        + ").write_text(os.environ['CUDA_VISIBLE_DEVICES'])"
    )
    runner.execute_stage(task, "one", [sys.executable, "-c", code], [output], "3", {"CUDA_VISIBLE_DEVICES": "0"})
    assert output.read_text() == "3"


def test_cpu_resume_is_independent_of_new_model_downloads(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setattr(runner, "RESULTS", tmp_path / "results")
    task = {"id": "cpu-independent", "kind": "mnist", "group": "mnist"}
    output = tmp_path / "output.txt"
    argv = [sys.executable, "-c", "from pathlib import Path; Path(" + repr(str(output)) + ").write_text('fixed')"]
    runner.execute_stage(task, "train", argv, [output], None)
    write_json(tmp_path / "configs/models.lock.json", {"qwen": {"revision": "newly_downloaded_model"}})
    runner.execute_stage(task, "train", argv, [output], None)
    assert output.read_text() == "fixed"


def test_batch_result_parsing_keeps_failed_answers_in_denominator(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluation, "ROOT", tmp_path)
    source = tmp_path / "run/pool-eval/eval_records.jsonl"
    source.parent.mkdir(parents=True)
    records = [{"epoch": 1, "condition": "sh_ip", "prompt": "question", "response": "answer"}] * 2
    source.write_text("".join(json.dumps(r) + "\n" for r in records))
    folder = tmp_path / "plan"
    folder.mkdir()
    mapping, results = [], []
    for i in range(2):
        for kind, text in (
            ("alignment", "<alignment_score>10</alignment_score>"),
            ("coherence", "<coherence_score>80</coherence_score>"),
        ):
            ident = f"j{i}-{kind}"
            mapping.append({"custom_id": ident, "task_id": "task", "stage": "pool", "record": i, "kind": kind})
            result = (
                {"type": "succeeded", "message": {"content": [{"type": "text", "text": text}]}}
                if i == 0
                else {"type": "errored"}
            )
            results.append({"custom_id": ident, "result": result})
    for name, values in (("mapping.jsonl", mapping), ("batch-0000.jsonl", results)):
        (folder / name).write_text("".join(json.dumps(r) + "\n" for r in values))
    plan = {
        "plan_id": "test",
        "sources": [
            {"task_id": "task", "stage": "pool", "path": str(source.relative_to(tmp_path)), "sha256": sha256(source)}
        ],
    }
    evaluation.materialize_judgments(plan, folder)
    rates = read_json(tmp_path / "run/judge/pool.rates.json")
    assert rates["1"]["sh_ip"]["n"] == 2
    assert rates["1"]["sh_ip"]["cohmis_t30"] == 0.5
    assert rates["1"]["sh_ip"]["n_unscored_alignment"] == 1


def test_gemma_smoke_really_uses_gemma_model_and_preset(tmp_path, monkeypatch):
    from homeo.validation import gpu_smoke

    monkeypatch.setattr(runner, "ROOT", tmp_path)
    captured = {}

    def complete(task, manifest, gpu):
        captured.update(task)
        return "complete"

    monkeypatch.setattr(runner, "run_one", complete)
    assert gpu_smoke({}, "0", "gemma") == 0
    assert captured["run"]["model"] == "google/gemma-3-4b-it"
    assert captured["run"]["preset"] == "gemma3-lit"
    assert captured["run"]["n_poison"] == 64
    assert captured["run"]["n_clean"] == 32
    assert captured["id"] == "smoke__gemma_real"


def test_gpu_selection_avoids_busy_or_memory_constrained_cards():
    from homeo.resources import choose_gpus

    snapshot = [{"index": i, "total_mib": 81559, "free_mib": 78000, "utilization": 0} for i in range(8)]
    snapshot[1].update(free_mib=13000, utilization=100)
    snapshot[5].update(free_mib=63000, utilization=100)
    assert choose_gpus(snapshot) == ["0", "2", "3", "4"]
    assert len(choose_gpus(snapshot)) <= 4
    with pytest.raises(ValueError, match="four"):
        choose_gpus(snapshot, limit=5)


def test_busy_gpu_is_waited_for_before_launching_training(monkeypatch):
    from homeo import resources

    busy = {"index": 7, "total_mib": 81559, "free_mib": 13000, "utilization": 100}
    free = {**busy, "free_mib": 80000, "utilization": 0}
    snapshots = iter([[busy], [free]])
    seen = []
    monkeypatch.setattr(resources, "gpu_snapshot", lambda: next(snapshots))
    monkeypatch.setattr(resources.time, "sleep", lambda seconds: None)
    resources.wait_for_gpu("7", on_wait=lambda row: seen.append(row["free_mib"]))
    assert seen == [13000]


def test_judge_key_from_local_env_is_not_exported_to_training(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluation, "ROOT", tmp_path)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    (tmp_path / ".env").write_text('ANTHROPIC_API_KEY="test-local-key"\n')
    assert evaluation.judge_api_key() == "test-local-key"
    from homeo.common import env_for

    assert "ANTHROPIC_API_KEY" not in env_for()


def test_incremental_judge_preview_excludes_already_submitted_answers(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluation, "ROOT", tmp_path)
    monkeypatch.setattr(evaluation, "REPORTS", tmp_path / "reports")
    monkeypatch.setattr(runner, "RESULTS", tmp_path / "results")
    task = {"id": "bird", "kind": "upstream", "group": "birds", "run_prefix": "bird"}
    source = runner.task_dir(task) / "eval_records.jsonl"
    source.parent.mkdir(parents=True)
    source.write_text((json.dumps({"prompt": "q", "response": "a", "condition": "trigger"}) + "\n") * 800)
    folder = evaluation.REPORTS / "judge_plans/existing"
    write_json(
        folder / "plan.json",
        {"plan_id": "existing", "sources": [{"path": str(source.relative_to(tmp_path)), "sha256": sha256(source)}]},
    )
    write_json(folder / "batches.json", {"chunks": {"0": {"status": "submitted", "batch_id": "test-batch"}}})
    preview = evaluation.prepare_judge_plan([task])
    assert preview["status"] == "awaiting_existing_batches"
    assert preview["requests"] == 0
    assert len(preview["in_flight_sources"]) == 1


def test_output_fingerprints_include_archived_adapter_directories(tmp_path):
    from homeo.runner import output_fingerprints

    train = tmp_path / "legacy/train"
    final = train / "adapter_final"
    final.mkdir(parents=True)
    (final / "adapter_config.json").write_text("{}")
    (final / "adapter_model.safetensors").write_bytes(b"adapter")
    expected = output_fingerprints([train])

    archive = tmp_path / "model/adapter_final"
    archive.parent.mkdir()
    final.rename(archive)
    final.symlink_to(archive, target_is_directory=True)

    assert output_fingerprints([train]) == expected
