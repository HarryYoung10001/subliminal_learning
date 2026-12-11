import hashlib
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest

from tools import model_store as store


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "ROOT", tmp_path)
    monkeypatch.setattr(store, "assert_idle", lambda scope: None)
    return tmp_path


def file(path, contents):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(contents)


def test_migration_preserves_hashes_and_paths(workspace):
    old = workspace / "Reference/Homeo/results/runs/test/train/checkpoints"
    dest = workspace / "model/Qwen3_8B/Homeo/test/checkpoints"
    file(old / "checkpoint-1/optimizer.pt", b"optimizer")
    file(old / "checkpoint-1/adapter_model.safetensors", b"weights")
    plan = store.Plan("homeo-pilot")
    plan.artifact_tree(old, dest)
    path = workspace / "plan.json"
    store.write(path, plan.as_dict())

    store.apply(path)
    assert old.is_symlink()
    assert (old / "checkpoint-1/adapter_model.safetensors").read_bytes() == b"weights"
    assert (dest / "checkpoint-1/optimizer.pt").read_bytes() == b"optimizer"
    journal = workspace / "model/.migrations/plan.json"
    assert store.read(journal)["status"] == "complete"
    store.rollback(journal)
    assert not dest.exists()
    assert not old.is_symlink()
    assert (old / "checkpoint-1/optimizer.pt").read_bytes() == b"optimizer"


def test_failed_verification_rolls_back_files_and_restores_shared_view(workspace):
    source = workspace / "Reference/Homeo/model.safetensors"
    borrowed = workspace / "Reference/SteeringVectorDistillation/model.safetensors"
    dest = workspace / "model/weights/model.safetensors"
    file(source, b"weights")
    borrowed.parent.mkdir(parents=True)
    borrowed.symlink_to(source)
    plan = store.Plan("svd")
    plan.move(source, dest)
    plan.link(source, dest, moves_away=True)
    plan.link(borrowed, dest)
    plan.checks[store.relative(source)] = "invalid-digest"
    path = workspace / "rollback-example.json"
    store.write(path, plan.as_dict())

    with pytest.raises(ValueError, match="checksum mismatch"):
        store.apply(path)

    assert not source.is_symlink()
    assert source.read_bytes() == borrowed.read_bytes() == b"weights"
    assert borrowed.readlink() == source
    assert not dest.exists()
    assert (
        store.read(workspace / "model/.migrations/rollback-example.json")["status"]
        == "rolled_back"
    )


def test_shared_revision_prepares_two_views_entirely_offline(workspace, monkeypatch):
    repo, rev = "google/gemma-3-4b-it", "1" * 40
    monkeypatch.setattr(store, "pins", lambda _: {"gemma": (repo, rev)})
    src = store.source_dir(repo, rev)
    for name in ("config.json", "tokenizer.json", "model.safetensors"):
        file(src / name, name.encode())
    spec = store.descriptor(repo, rev, store.payload_hashes(src))
    store.write(
        store.index_path(),
        {"schema": 1, "sources": {f"{repo}@{rev}": spec}, "auxiliary": {}},
    )

    def unexpected(*args, **kwargs):
        raise AssertionError(
            "Offline reuse must not attempt a model download or cache lookup"
        )

    monkeypatch.setattr(store, "local_cache", unexpected)
    monkeypatch.setitem(
        sys.modules,
        "huggingface_hub",
        SimpleNamespace(snapshot_download=unexpected),
    )
    for _ in range(2):
        for project in (store.HOME, store.SV):
            store.prepare_snapshot(project, "gemma")
    for project in (store.HOME, store.SV):
        alias = store.alias_dir(project, "gemma")
        assert (alias / "model.safetensors").resolve() == src / "model.safetensors"
        assert (alias / store.MARKERS[project]).is_file()


def test_concurrent_projects_publish_one_download(workspace, monkeypatch):
    repo, rev = "google/gemma-3-4b-it", "2" * 40
    monkeypatch.setattr(store, "pins", lambda _: {"gemma": (repo, rev)})
    monkeypatch.setattr(store, "local_cache", lambda *args: ())
    calls = []

    def download(repo_id, *, revision, local_dir, **kwargs):
        calls.append((repo_id, revision))
        for name in ("config.json", "tokenizer.json", "model.safetensors"):
            file(local_dir / name, name.encode())

    monkeypatch.setitem(
        sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=download)
    )
    with ThreadPoolExecutor(max_workers=2) as workers:
        list(
            workers.map(
                lambda project: store.prepare_snapshot(project, "gemma"),
                (store.HOME, store.SV),
            )
        )

    assert calls == [(repo, rev)]
    assert (store.alias_dir(store.HOME, "gemma") / "model.safetensors").resolve() == (
        store.alias_dir(store.SV, "gemma") / "model.safetensors"
    ).resolve()


def test_sae_restores_a_missing_legacy_view_without_redownloading(
    workspace, monkeypatch
):
    repo, rev, name = "example/sae", "3" * 40, "layer/trainer/ae.pt"
    weights = b"SAE weights"
    expected = {
        "repo": repo,
        "revision": rev,
        "filename": name,
        "sha256": hashlib.sha256(weights).hexdigest(),
    }
    project = store.project_dir(store.SV)
    store.write(
        project / "configs/main.json",
        {"auxiliary_inputs": {"sae": [repo, "model", rev, name]}},
    )
    store.write(project / "configs/inputs.lock.json", {"auxiliary": {"sae": expected}})
    calls = []

    def download(repo_id, filename, *, revision, local_dir, **kwargs):
        calls.append((repo_id, filename, revision))
        fetched = Path(local_dir) / filename
        file(fetched, weights)
        return str(fetched)

    monkeypatch.setitem(
        sys.modules, "huggingface_hub", SimpleNamespace(hf_hub_download=download)
    )
    store.prepare_sae()
    legacy = project / "inputs/sae" / name
    legacy.unlink()
    store.prepare_sae()

    assert calls == [(repo, name, rev)]
    assert legacy.resolve() == store.sae_path(expected)
    assert legacy.read_bytes() == weights
    assert store.read(project / "inputs/sae/.svd-input.json") == expected
