from svd_repro import runner
from svd_repro.io import load, sha256, write
from svd_repro.manifest import CONFIG, Task, build_manifest, select


def test_dag_is_topological_and_smoke_is_isolated():
    tasks = build_manifest()
    covered = set()
    for suite in ("main", "smoke"):
        seen = set()
        for task in select(tasks, suite):
            assert set(task.deps) <= seen
            assert ("smoke" in task.groups) == (suite == "smoke")
            seen.add(task.id)
        assert not covered.intersection(seen)
        covered.update(seen)
    assert covered == tasks.keys()


def test_paper_configuration_and_selected_dependencies():
    tasks = build_manifest()
    chosen = [
        task.id for task in select(tasks, "main", ["4"], ["eval-qwen-teacher-add-1"])
    ]
    assert chosen == [
        "teacher-qwen-cat",
        "data-qwen-teacher-add",
        "train-qwen-teacher-add-1",
        "eval-qwen-teacher-add-1",
    ]
    addition = tasks["data-qwen-teacher-add"]
    assert addition.params["asset"] is None
    assert addition.params["intervention"][:3] == [23, 23, 3]
    assert tasks["train-qwen-cat-1"].params["epochs"] == 2
    assert tasks["train-qwen-cat-1"].params["steps"][-1] == 1000
    assert all(
        tasks[f"svd-train-random-{seed}"].params["epochs"] == 10
        for seed in CONFIG["svd_seeds"]
    )


def test_completed_artifact_mutation_is_stale(tmp_path, monkeypatch):
    task = Task("sample", "zoo_point", None, ["5a"], (), gpus=0)
    monkeypatch.setattr(
        runner, "artifact", lambda task, name="output.json": tmp_path / task / name
    )

    def worker(*args, **kwargs):
        write(tmp_path / task.id / "output.json", {"rate": 0.5})
        return runner.subprocess.CompletedProcess(args[0], 0)

    monkeypatch.setattr(runner.subprocess, "run", worker)
    tasks = {task.id: task}
    state = tmp_path / task.id / "state.json"
    output = tmp_path / task.id / "output.json"
    assert runner.run_one(task, tasks, None, "sdpa") == "complete"
    assert load(state)["artifacts"]["output.json"] == sha256(output)
    assert runner.run_one(task, tasks, None, "sdpa") == "complete"
    write(output, {"rate": 0.99})
    assert runner.run_one(task, tasks, None, "sdpa") == "stale"


def test_dependency_blocks_before_spawning_worker(tmp_path, monkeypatch):
    monkeypatch.setattr(
        runner, "artifact", lambda task, name="output.json": tmp_path / task / name
    )
    parent = Task("parent", "zoo_point", None, ["5a"], (), gpus=0)
    child = Task("child", "zoo_point", None, ["5a"], ("parent",), gpus=0)
    assert (
        runner.run_one(child, {"child": child, "parent": parent}, None, "sdpa")
        == "blocked"
    )
    assert "parent" in runner.state(child)["reason"]
    assert not (tmp_path / "child/stage.log").exists()


def test_defer_judge_keeps_upstream_work_and_skips_dependent_training():
    from svd_repro.manifest import needs_judge

    tasks = build_manifest()
    eligible = {task.id for task in select(tasks, "main", defer_judge=True)}
    assert all(
        not needs_judge(tasks[id_]) and set(tasks[id_].deps) <= eligible
        for id_ in eligible
    )
    assert "train-qwen-neutral-1" in eligible
    assert "svd-answers-pirate-42" in eligible
    assert "svd-judge-pirate-42" not in eligible
    assert "data-qwen-dog" not in eligible
    assert "train-qwen-dog-1" not in eligible


def test_outputs_include_linked_model_and_retained_checkpoints(tmp_path, monkeypatch):
    task = Task("sample", "train", "qwen", ["2"], (), {"steps": [1]})
    legacy = tmp_path / "results/sample"
    monkeypatch.setattr(
        runner, "artifact", lambda task, name="output.json": legacy / name
    )
    write(legacy / "output.json", {"steps": 1})
    for slot in ("model", "checkpoints"):
        path = legacy / slot
        path.mkdir()
        (path / "adapter_model.safetensors").write_bytes(slot.encode())
    expected = runner.outputs(task)

    for slot in ("model", "checkpoints"):
        path = legacy / slot
        relocated = tmp_path / slot
        path.rename(relocated)
        path.symlink_to(relocated, target_is_directory=True)

    assert runner.outputs(task) == expected
    assert {
        "model/adapter_model.safetensors",
        "checkpoints/adapter_model.safetensors",
    } <= expected.keys()
