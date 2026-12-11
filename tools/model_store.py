"""Central model snapshots and checkpoint storage for the reproduction harnesses."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SV = "SteeringVectorDistillation"
HOME = "Homeo"
NAMES = {
    "Qwen/Qwen3-8B": "Qwen3_8B",
    "Qwen/Qwen2.5-7B-Instruct": "Qwen2_5_7B_Instruct",
    "google/gemma-3-4b-it": "Gemma_3_4B_IT",
    "allenai/Olmo-3-7B-Instruct": "OLMo_3_7B_Instruct",
    "papluca/xlm-roberta-base-language-detection": "XLM_RoBERTa_Language_Detection",
    "meta-llama/Llama-3.1-8B-Instruct": "Llama_3_1_8B_Instruct",
}
SLOTS = {
    HOME: ("adapter_final", "epoch_adapters", "checkpoints"),
    SV: ("model", "checkpoints"),
}
MARKERS = {HOME: ".snapshot_complete.json", SV: ".svd-snapshot.json"}
PILOT = "results/runs/c1-nb0-s101/train"


def read(path, default=None):
    return json.loads(path.read_text()) if path.is_file() else default


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as handle:
        tmp = Path(handle.name)
        try:
            json.dump(data, handle, ensure_ascii=False, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
            handle.close()
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def hash_file(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


@contextmanager
def store_lock(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def present(path):
    return path.exists() or path.is_symlink()


def relative(path, root=None):
    return path.relative_to(ROOT if root is None else root).as_posix()


def rooted(value):
    path = Path(value)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"Expected workspace-relative path: {value}")
    return ROOT / path


def subpath(name):
    path = Path(name)
    if not path.parts or path.is_absolute() or ".." in path.parts:
        raise ValueError(f"Invalid relative name: {name}")
    return path


def project_dir(project):
    return ROOT / "Reference" / project


def index_path():
    return ROOT / "model/catalog.json"


def index():
    return read(index_path(), {"schema": 1, "sources": {}, "auxiliary": {}})


def source_dir(repo, revision):
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError(f"Expected a complete revision for {repo}: {revision}")
    return ROOT / "model" / NAMES[repo] / "source" / revision


def pins(project):
    base = project_dir(project)
    if project == HOME:
        return {
            alias: (entry["repo_id"], entry["revision"])
            for alias, entry in read(base / "configs/models.lock.json").items()
        }
    return {
        alias: tuple(value)
        for alias, value in read(base / "configs/main.json")["models"].items()
    }


def alias_dir(project, alias):
    return project_dir(project) / "inputs/models" / alias


def view_hashes(project, alias, repo, rev):
    stamp = read(alias_dir(project, alias) / MARKERS[project])
    if stamp is None:
        return None
    registered = stamp["repo_id"] if project == HOME else stamp["repo"]
    if (registered, stamp["revision"]) != (repo, rev):
        raise ValueError(
            f"Legacy marker does not match pinned {repo}@{rev}: {project}/{alias}"
        )
    if project == HOME:
        return {entry["path"]: entry["sha256"] for entry in stamp["files"]}
    return stamp["file_hashes"]


def payload_hashes(directory):
    return {
        relative(path, directory): hash_file(path)
        for path in sorted(directory.rglob("*"))
        if path.is_file()
        and not any(part.startswith(".") for part in path.relative_to(directory).parts)
    }


def validate_payload(directory, expected):
    if not directory.is_dir():
        raise ValueError(f"Missing registered model: {directory}")
    for name, digest in expected.items():
        path = directory / subpath(name)
        if not path.is_file() or hash_file(path) != digest:
            raise ValueError(f"Model checksum mismatch: {path}")
    loadable(directory, expected)


def loadable(directory, files):
    if "config.json" not in files or not any(
        name.endswith((".safetensors", "pytorch_model.bin")) for name in files
    ):
        raise ValueError(f"Incomplete model files: {directory}")
    tokenizer = {
        "tokenizer.json",
        "tokenizer.model",
        "spiece.model",
        "vocab.json",
        "vocab.txt",
    }
    if not tokenizer.intersection(files):
        raise ValueError(f"Missing tokenizer files: {directory}")
    if (
        any("-of-" in name and name.endswith(".safetensors") for name in files)
        and "model.safetensors.index.json" not in files
    ):
        raise ValueError(f"Missing safetensors shard index: {directory}")
    for name in ("model.safetensors.index.json", "pytorch_model.bin.index.json"):
        if name in files:
            shards = set(read(directory / name)["weight_map"].values())
            if not shards <= files.keys():
                raise ValueError(f"Missing weight shard for {directory / name}")


def descriptor(repo, rev, files=None):
    path = source_dir(repo, rev)
    return {
        "repo": repo,
        "revision": rev,
        "path": relative(path),
        "files": files or {},
        "status": "ready" if files else "unavailable",
    }


def relative_target(path, target):
    return os.path.relpath(target, path.parent)


def link_atomic(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not present(path):
        path.symlink_to(value)
        return
    if not path.is_symlink():
        raise ValueError(f"Refusing to replace a regular path: {path}")
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=".model-link-") as work:
        temporary = Path(work) / "link"
        temporary.symlink_to(value)
        os.replace(temporary, path)


class Plan:
    def __init__(self, scope):
        self.scope = scope
        self.before = index()
        self.after = json.loads(json.dumps(self.before))
        self.moves = []
        self.links = []
        self.records = {}
        self.checks = {}
        self.by_destination = {}

    def move(self, path, target, *, checksum=None):
        if present(target) or target in self.by_destination:
            raise ValueError(f"Migration target already exists: {target}")
        self.moves.append({"source": relative(path), "target": relative(target)})
        self.by_destination[target] = path
        if checksum is not None:
            self.checks[relative(target)] = checksum

    def link(self, path, target, *, moves_away=False):
        new = relative_target(path, target)
        old = os.readlink(path) if path.is_symlink() else None
        if old != new:
            if present(path) and old is None and not moves_away:
                raise ValueError(f"Would replace an existing regular path: {path}")
            self.links.append(
                {
                    "path": relative(path),
                    "old": old,
                    "new": new,
                    "target": relative(target),
                }
            )

    def source(self, repo, rev, views):
        key = f"{repo}@{rev}"
        dest = source_dir(repo, rev)
        existing = self.before["sources"].get(key)
        expected = dict(existing["files"]) if existing else {}
        available = []
        for project, alias in views:
            hashes = view_hashes(project, alias, repo, rev)
            if hashes is None:
                continue
            base = alias_dir(project, alias)
            for name, digest in hashes.items():
                path = base / subpath(name)
                if not path.is_file():
                    raise ValueError(f"Legacy snapshot is missing {path}")
                if name in expected and expected[name] != digest:
                    raise ValueError(f"Conflicting files for {key}: {name}")
                expected[name] = digest
                available.append((path, name, digest))
        if not expected:
            self.after["sources"][key] = descriptor(repo, rev)
            return
        real_checked = {}
        for path, name, digest in available:
            real = path.resolve(strict=True)
            if real not in real_checked:
                real_checked[real] = hash_file(real)
            if real_checked[real] != digest:
                raise ValueError(f"Legacy checksum mismatch: {path}")
            target = dest / name
            if target.is_file():
                if target.resolve() not in real_checked:
                    real_checked[target.resolve()] = hash_file(target)
                if real_checked[target.resolve()] != digest:
                    raise ValueError(f"Existing central file conflicts: {target}")
            elif target not in self.by_destination:
                if path.is_symlink():
                    if not real.is_relative_to(ROOT):
                        raise ValueError(f"Weight points outside the workspace: {path}")
                    self.move(real, target, checksum=digest)
                else:
                    self.move(path, target, checksum=digest)
            if path != self.by_destination.get(target) and not path.is_symlink():
                raise ValueError(
                    f"Duplicate materialized source needs review before consolidation: {path}"
                )
            self.link(
                path, target, moves_away=(path == self.by_destination.get(target))
            )
            self.checks[relative(path)] = digest
        self.after["sources"][key] = descriptor(repo, rev, expected)

    def artifact_tree(self, old, dest):
        if old.is_symlink():
            if old.resolve() != dest:
                raise ValueError(f"Unexpected archive target: {old}")
            return (len(payload_hashes(dest)), 0)
        if not old.is_dir():
            return (0, 0)
        checks = payload_hashes(old)
        if any(path.is_symlink() for path in old.rglob("*")):
            raise ValueError(f"Nested link in training output: {old}")
        self.move(old, dest)
        self.link(old, dest, moves_away=True)
        for name, checksum in checks.items():
            self.checks[relative(old / name)] = checksum
        return len(checks), 1

    def as_dict(self):
        return {
            "scope": self.scope,
            "before": self.before,
            "after": self.after,
            "moves": self.moves,
            "links": self.links,
            "records": self.records,
            "checks": self.checks,
        }


def slug(value):
    result = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip(".")
    if not result:
        raise ValueError(f"Empty archive name: {value}")
    return result


def home_task_info(task):
    model = task.get("run", task).get("model", "Qwen/Qwen3-8B")
    aliases = pins(HOME)
    repo, rev = next(
        (value for key, value in aliases.items() if model in (key, value[0])),
        (None, None),
    )
    if repo is None:
        raise ValueError(f"Unknown Homeo model {model}")
    run_id = task.get("run_prefix", task["id"])
    group = task.get("group", "legacy")
    experiment = task.get("experiment") or task.get("family") or group
    seed = task.get("run", {}).get("seed", task.get("seed"))
    return repo, rev, group, experiment, slug(run_id), seed


def svd_task_info(task):
    p = task["params"]
    task_id = task["id"]
    repo, rev = pins(SV)[task["model"]]
    first_dep = task["deps"][0] if task["deps"] else ""
    if task_id.startswith("smoke-"):
        family, experiment = "diagnostics", "smoke"
    elif task_id.startswith("svd-"):
        family, experiment = "svd", task_id.removeprefix("svd-train-").rsplit("-", 1)[0]
    elif task_id.startswith("optim-"):
        family, experiment = "optimizers", p.get("optimizer", "scales")
    elif "teacher-" in first_dep:
        family, experiment = "teacher_intervention", first_dep.rsplit("-", 1)[-1]
    elif "5a" in task["groups"] and first_dep not in ("data-qwen-cat",):
        family, experiment = "zoo", first_dep.rsplit("-", 1)[-1]
    else:
        family, experiment = "classical", first_dep.rsplit("-", 1)[-1]
    return repo, rev, family, experiment, slug(task_id), p.get("seed")


def run_record(project, old, info):
    repo, rev, family, experiment, run_id, seed = info
    dest = (
        ROOT
        / "model"
        / NAMES[repo]
        / project
        / slug(family)
        / slug(experiment)
        / run_id
    )
    record = {
        "project": project,
        "repo": repo,
        "revision": rev,
        "family": family,
        "experiment": experiment,
        "run_id": run_id,
        "seed": seed,
        "legacy_path": relative(old),
    }
    return dest, record


def add_run(plan, project, old, info):
    dest, record = run_record(project, old, info)
    used = False
    for name in SLOTS[project]:
        _, moved = plan.artifact_tree(old / name, dest / name)
        used |= bool(moved)
    if used:
        target = dest / "run.json"
        if (
            relative(target) in plan.records
            and plan.records[relative(target)] != record
        ):
            raise ValueError(f"Two runs map onto {dest}")
        previous = read(target)
        if previous is not None and previous != record:
            raise ValueError(f"Archive metadata conflicts at {target}")
        if previous is None:
            plan.records[relative(target)] = record
        print(
            f"{project}: {record['family']}/{record['experiment']}/{record['run_id']}",
            file=sys.stderr,
        )


def peek_base(path, project):
    cfg = next(path.rglob("adapter_config.json"), None)
    if cfg is None:
        return None
    base = read(cfg).get("base_model_name_or_path")
    for alias, value in pins(project).items():
        if base in (value[0], str(alias_dir(project, alias))):
            return value
    raise ValueError(f"Could not identify base model in {cfg}")


def home_runs(plan, pilot):
    project = project_dir(HOME)
    runs = project / "results/runs"
    tasks = read(project / "configs/main.json")["tasks"]
    by_path = {t.get("run_prefix", t["id"]): t for t in tasks}
    candidates = [project / PILOT] if pilot else sorted(runs.rglob("train"))
    for path in candidates:
        if not any(
            (path / name).is_dir() and not (path / name).is_symlink()
            for name in SLOTS[HOME]
        ):
            continue
        old_id = relative(path.parent, runs)
        actual = peek_base(path, HOME)
        task = by_path.get(old_id) or read(path.parent / "reproduction_config.json")
        if task and task.get("run_prefix", task.get("id")) == old_id:
            info = home_task_info(task)
            if actual and actual != info[:2]:
                raise ValueError(
                    f"Run base disagrees with the Homeo manifest: {old_id}"
                )
        elif actual:
            family = "diagnostics" if old_id.startswith("smoke/") else "legacy"
            info = (
                *actual,
                family,
                "smoke" if family == "diagnostics" else "unlisted",
                slug(old_id),
                (task or {}).get("run", {}).get("seed", (task or {}).get("seed")),
            )
        else:
            raise ValueError(f"No reproducible model identity for {old_id}")
        add_run(plan, HOME, path, info)


def svd_runs(plan):
    project = project_dir(SV)
    runs = project / "results/runs"
    # The harness stores the actual Task, including dependencies and training
    # options, in input.json before launching the child.
    for path in sorted(runs.iterdir()):
        if not path.is_dir() or not any((path / name).is_dir() for name in SLOTS[SV]):
            continue
        task = read(path / "input.json", {}).get("task")
        if task is None or task["kind"] != "train":
            raise ValueError(f"No SVD training input manifest in {path}")
        add_run(plan, SV, path, svd_task_info(task))
    diagnostics = project / "results/diagnostics"
    for path in sorted(diagnostics.rglob("model")):
        archived = path.parent
        if path.is_symlink() or not path.is_dir():
            continue
        actual = peek_base(path, SV)
        if actual:
            key = relative(archived, diagnostics)
            add_run(
                plan,
                SV,
                archived,
                (*actual, "diagnostics", "archived_smoke", slug(key), None),
            )


def sae_path(stamp):
    return (
        ROOT
        / "model/Qwen2_5_7B_Instruct/auxiliary/sae"
        / subpath(stamp["revision"])
        / subpath(stamp["filename"])
    )


def sae_plan(plan):
    base = project_dir(SV) / "inputs/sae"
    stamp = read(base / ".svd-input.json")
    if not stamp:
        return
    file = base / subpath(stamp["filename"])
    target = sae_path(stamp)
    if hash_file(file) != stamp["sha256"]:
        raise ValueError(f"SAE checksum mismatch at {file}")
    if not file.is_symlink():
        plan.move(file, target, checksum=stamp["sha256"])
        plan.link(file, target, moves_away=True)
    elif file.resolve() != target:
        raise ValueError(f"Unexpected SAE target: {file}")
    plan.checks[relative(file)] = stamp["sha256"]
    plan.after["auxiliary"]["svd-sae"] = {**stamp, "path": relative(target)}


def migration_plan(scope):
    plan = Plan(scope)
    keys = {}
    for project in (HOME, SV):
        for alias, (repo, rev) in pins(project).items():
            keys.setdefault((repo, rev), []).append((project, alias))
    for (repo, rev), views in keys.items():
        shared = len(views) > 1
        include = (
            (
                scope == "homeo-pilot"
                and repo
                in ("Qwen/Qwen3-8B", "papluca/xlm-roberta-base-language-detection")
            )
            or (scope == "homeo" and not shared and views[0][0] == HOME)
            or (scope == "svd" and any(project == SV for project, _ in views))
        )
        if include:
            plan.source(repo, rev, views)
    if scope in ("homeo-pilot", "homeo"):
        home_runs(plan, pilot=scope == "homeo-pilot")
    if scope == "svd":
        svd_runs(plan)
        sae_plan(plan)
    return plan.as_dict()


def assert_idle(scope):
    """Only inspect this user's harness processes in the two affected projects."""
    affected = {HOME, SV} if scope == "svd" else {HOME}
    commands = {
        "homeo.worker",
        "svd_repro.worker",
        "--worker",
        "hl.train.train",
        "reproduce.py",
    }
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit():
            continue
        try:
            if proc.stat().st_uid != os.getuid():
                continue
            cwd = (proc / "cwd").resolve(strict=True)
            if not any(
                cwd.is_relative_to(project_dir(project)) for project in affected
            ):
                continue
            args = set(os.fsdecode((proc / "cmdline").read_bytes()).split("\0"))
        except (OSError, RuntimeError):
            continue
        if commands.intersection(Path(arg).name for arg in args if arg):
            raise RuntimeError(
                f"Wait for the affected reproduction process to stop: PID {proc.name}"
            )


def verify_checks(checks):
    checked = {}
    for rel, digest in checks.items():
        path = rooted(rel)
        real = path.resolve(strict=True)
        if not real.is_file() or not real.is_relative_to(ROOT):
            raise ValueError(f"Archive target is not a workspace file: {path}")
        if real not in checked:
            checked[real] = hash_file(real)
        if checked[real] != digest:
            raise ValueError(f"Migrated checksum mismatch: {path}")


def undo(plan):
    for entry in reversed(plan["links"]):
        path = rooted(entry["path"])
        if path.is_symlink() and os.readlink(path) == entry["new"]:
            if entry["old"] is None:
                path.unlink()
            else:
                link_atomic(path, entry["old"])
    for old, record in plan["records"].items():
        path = rooted(old)
        if read(path) == record:
            path.unlink()
    for entry in reversed(plan["moves"]):
        old, new = rooted(entry["source"]), rooted(entry["target"])
        if present(new):
            if present(old):
                raise ValueError(f"Rollback conflict at {old}")
            old.parent.mkdir(parents=True, exist_ok=True)
            os.rename(new, old)
    if index() == plan["after"] and plan["after"] != plan["before"]:
        write(index_path(), plan["before"])


def apply(plan_path):
    plan = read(plan_path)
    if plan is None:
        raise ValueError(f"Missing plan: {plan_path}")
    journal = ROOT / "model/.migrations" / f"{plan_path.stem}.json"
    with store_lock(ROOT / "model/.store.lock"):
        assert_idle(plan["scope"])
        if journal.exists():
            raise ValueError(f"Already attempted this migration. Inspect {journal}.")
        current_index = index()
        if current_index != plan["before"]:
            if plan["after"] != plan["before"]:
                raise ValueError(
                    "Model catalog changed after preview. Regenerate the plan."
                )
            # A run-only plan may precede an unrelated snapshot import.
            plan["before"] = plan["after"] = current_index
        for entry in plan["moves"]:
            old, new = rooted(entry["source"]), rooted(entry["target"])
            if (
                not old.exists()
                or old.is_symlink()
                or present(new)
                or old.stat().st_dev != ROOT.stat().st_dev
            ):
                raise ValueError(f"Migration preflight failed for {old} -> {new}")
        moving = {entry["source"] for entry in plan["moves"]}
        for entry in plan["links"]:
            path = rooted(entry["path"])
            actual = os.readlink(path) if path.is_symlink() else None
            is_moving = entry["path"] in moving
            if actual != entry["old"] or (
                present(path) and actual is None and not is_moving
            ):
                raise ValueError(f"Legacy path changed after preview: {path}")
        for path in plan["records"]:
            if present(rooted(path)):
                raise ValueError(f"Archive metadata already exists: {path}")
        write(journal, {"status": "applying", "plan": plan})
        try:
            for entry in plan["moves"]:
                old, new = rooted(entry["source"]), rooted(entry["target"])
                new.parent.mkdir(parents=True, exist_ok=True)
                os.rename(old, new)
            for entry in plan["links"]:
                path, target = rooted(entry["path"]), rooted(entry["target"])
                if not target.exists():
                    raise ValueError(f"Missing migration target: {target}")
                link_atomic(path, entry["new"])
            verify_checks(plan["checks"])
            for path, data in plan["records"].items():
                write(rooted(path), data)
            write(index_path(), plan["after"])
        except BaseException:
            undo(plan)
            write(journal, {"status": "rolled_back", "plan": plan})
            raise
        write(journal, {"status": "complete", "plan": plan})
    print(
        f"{plan['scope']}: {len(plan['moves'])} moves, {len(plan['links'])} links, "
        f"{len(plan['records'])} runs, {len(plan['checks'])} verified files."
    )


def rollback(path):
    with store_lock(ROOT / "model/.store.lock"):
        transaction = read(path)
        plan = transaction["plan"]
        assert_idle(plan["scope"])
        if transaction["status"] == "rolled_back":
            return
        if index() not in (plan["before"], plan["after"]):
            raise ValueError("Roll back later catalog transactions before this one.")
        undo(plan)
        write(path, {"status": "rolled_back", "plan": plan})


def ensure_run(project, task):
    info = home_task_info(task) if project == HOME else svd_task_info(task)
    if project == HOME:
        working = task.get("run_prefix", task["id"])
        old = project_dir(project) / "results/runs" / subpath(working) / "train"
    else:
        old = project_dir(project) / "results/runs" / subpath(task["id"])
    dest, record = run_record(project, old, info)
    with store_lock(ROOT / "model/.store.lock"):
        archived = dest / "run.json"
        if archived.is_file() and read(archived) != record:
            raise ValueError(
                f"Training slot is already assigned to another run: {dest}"
            )
        for name in SLOTS[project]:
            path, target = old / name, dest / name
            if path.is_symlink() and path.resolve() != target:
                raise ValueError(f"Unexpected link for training directory: {path}")
            if present(path) and not path.is_symlink() and not path.is_dir():
                raise ValueError(f"Expected training directory: {path}")
        for name in SLOTS[project]:
            path, target = old / name, dest / name
            if path.is_dir() and not path.is_symlink():
                # An existing legacy run is handled in a quiescent migration.
                continue
            if not path.is_symlink():
                target.mkdir(parents=True, exist_ok=True)
                link_atomic(path, relative_target(path, target))
        if not archived.is_file():
            write(archived, record)


def create_view(project, alias, repo, rev, spec):
    base = alias_dir(project, alias)
    source = rooted(spec["path"])
    prior = view_hashes(project, alias, repo, rev)
    if prior is None and project == SV:
        locked = read(project_dir(project) / "configs/models.lock.json", {}).get(alias)
        if locked:
            if (locked["repo"], locked["revision"]) != (repo, rev):
                raise ValueError(f"SVD lock differs from pinned {repo}@{rev}")
            prior = locked["file_hashes"]
    if prior is None and project == SV:
        prior = {
            name: digest
            for name, digest in spec["files"].items()
            if not Path(name).name.startswith(".")
        }
    files = prior if prior is not None else spec["files"]
    for name, digest in files.items():
        if spec["files"].get(name) != digest:
            raise ValueError(
                f"Project marker conflicts with central {repo}@{rev}: {name}"
            )
        dst = base / subpath(name)
        target = source / name
        if present(dst) and (not dst.is_file() or dst.resolve() != target.resolve()):
            raise ValueError(f"Legacy view conflicts: {dst}. Consolidate it first.")
    base.mkdir(parents=True, exist_ok=True)
    for name in files:
        dst = base / name
        target = source / name
        value = relative_target(dst, target)
        if not dst.is_symlink() or os.readlink(dst) != value:
            link_atomic(dst, value)
    marker = base / MARKERS[project]
    if not marker.is_file():
        data = (
            {
                "repo_id": repo,
                "revision": rev,
                "files": [
                    {
                        "path": name,
                        "sha256": digest,
                        "size_bytes": (source / name).stat().st_size,
                    }
                    for name, digest in files.items()
                ],
            }
            if project == HOME
            else {"repo": repo, "revision": rev, "file_hashes": files}
        )
        write(marker, data)


def hf_token():
    token = os.environ.get("HF_TOKEN")
    key = ROOT / "HFtokens.txt"
    if not token and key.is_file():
        entry = re.search(r"hf_[A-Za-z0-9]+", key.read_text())
        if entry:
            token = entry.group()
    return token


def local_cache(repo, rev):
    from huggingface_hub import constants

    cache = [Path(constants.HF_HUB_CACHE), project_dir(HOME) / ".cache/huggingface/hub"]
    for root in dict.fromkeys(cache):
        p = root / f"models--{repo.replace('/', '--')}" / "snapshots" / rev
        if p.is_dir():
            yield p


def import_cache(candidate, staging):
    files = payload_hashes(candidate)
    loadable(candidate, files)
    for name in files:
        old, new = (candidate / name).resolve(strict=True), staging / name
        new.parent.mkdir(parents=True, exist_ok=True)
        if old.stat().st_dev == new.parent.stat().st_dev:
            os.link(old, new)
        else:
            shutil.copy2(old, new)
    return files


def prepare_snapshot(project, alias):
    repo, rev = pins(project)[alias]
    key = f"{repo}@{rev}"
    src = source_dir(repo, rev)
    with store_lock(ROOT / "model/.store.lock"):
        cat = index()
        spec = cat["sources"].get(key)
        if spec and spec["status"] == "ready":
            validate_payload(src, spec["files"])
            create_view(project, alias, repo, rev, spec)
            print(f"Reused {repo}@{rev} from {relative(src)}")
            return
        prior = view_hashes(project, alias, repo, rev)
        if prior:
            validate_payload(alias_dir(project, alias), prior)
            print(
                f"Reused local {repo}@{rev} from {relative(alias_dir(project, alias))}"
            )
            return
        # Another legacy project may own this revision before its maintenance
        # window. Reuse that view without downloading or moving its files.
        for other in (HOME, SV):
            for other_alias, pin in pins(other).items():
                if pin != (repo, rev) or (other, other_alias) == (project, alias):
                    continue
                old = view_hashes(other, other_alias, repo, rev)
                if old:
                    base = alias_dir(other, other_alias)
                    validate_payload(base, old)
                    create_view(
                        project,
                        alias,
                        repo,
                        rev,
                        {**descriptor(repo, rev, old), "path": relative(base)},
                    )
                    print(f"Reused local {repo}@{rev} from {relative(base)}")
                    return
        if present(src):
            raise ValueError(f"Unregistered central directory already exists: {src}")
        src.parent.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix=".download-", dir=src.parent))
        try:
            files = None
            for candidate in local_cache(repo, rev):
                try:
                    files = import_cache(candidate, staging)
                    break
                except ValueError:
                    # Incomplete local cache, no files have been installed.
                    continue
            if files is None:
                from huggingface_hub import snapshot_download

                snapshot_download(
                    repo,
                    revision=rev,
                    local_dir=staging,
                    token=hf_token(),
                    max_workers=4,
                    ignore_patterns=[
                        "*.gguf",
                        "*.onnx",
                        "*.msgpack",
                        "*.h5",
                        "*.tflite",
                    ],
                )
                files = payload_hashes(staging)
            validate_payload(staging, files)
            if project == SV:
                known = read(project_dir(project) / "configs/models.lock.json", {}).get(
                    alias
                )
                if known and any(
                    files.get(name) != digest
                    for name, digest in known["file_hashes"].items()
                ):
                    raise ValueError(
                        f"Downloaded model does not match the SVD lock: {repo}@{rev}"
                    )
            os.rename(staging, src)
            spec = descriptor(repo, rev, files)
            cat["sources"][key] = spec
            write(index_path(), cat)
            create_view(project, alias, repo, rev, spec)
        finally:
            if staging.exists():
                shutil.rmtree(staging)
    print(f"Prepared {repo}@{rev} at {relative(src)}")


def prepare_sae():
    project = project_dir(SV)
    repo, repo_type, revision, filename = read(project / "configs/main.json")[
        "auxiliary_inputs"
    ]["sae"]
    expected = read(project / "configs/inputs.lock.json")["auxiliary"]["sae"]
    if expected != {
        "repo": repo,
        "revision": revision,
        "filename": filename,
        "sha256": expected["sha256"],
    }:
        raise ValueError("SAE configuration differs from the input lock.")
    base = project / "inputs/sae"
    marker = base / ".svd-input.json"
    legacy = base / subpath(filename)
    target = sae_path(expected)
    entry = {**expected, "path": relative(target)}
    with store_lock(ROOT / "model/.store.lock"):
        catalog = index()
        current = catalog["auxiliary"].get("svd-sae")
        if current not in (None, entry) or read(marker, expected) != expected:
            raise ValueError("SAE metadata differs from the input lock.")
        if legacy.is_file() and not legacy.is_symlink():
            if hash_file(legacy) != expected["sha256"]:
                raise ValueError(f"SAE checksum mismatch: {legacy}")
            # Keep a pre-migration regular file available for the quiescent cutover.
        else:
            if not target.is_file():
                from huggingface_hub import hf_hub_download

                target.parent.mkdir(parents=True, exist_ok=True)
                with tempfile.TemporaryDirectory(dir=target.parent) as staging:
                    fetched = Path(
                        hf_hub_download(
                            repo,
                            filename,
                            repo_type=repo_type,
                            revision=revision,
                            local_dir=staging,
                            token=hf_token(),
                        )
                    )
                    if hash_file(fetched) != expected["sha256"]:
                        raise ValueError(f"Downloaded SAE checksum mismatch: {fetched}")
                    os.rename(fetched, target)
            elif hash_file(target) != expected["sha256"]:
                raise ValueError(f"SAE checksum mismatch: {target}")
            if current is None:
                catalog["auxiliary"]["svd-sae"] = entry
                write(index_path(), catalog)
            if not legacy.is_symlink() or legacy.resolve() != target:
                link_atomic(legacy, relative_target(legacy, target))
        if not marker.is_file():
            write(marker, expected)


def verify_store():
    checked = index()
    for spec in checked["sources"].values():
        if spec["status"] == "ready":
            validate_payload(rooted(spec["path"]), spec["files"])
    verify_checks(
        {item["path"]: item["sha256"] for item in checked["auxiliary"].values()}
    )
    print(
        f"Verified {sum(s['status'] == 'ready' for s in checked['sources'].values())} central snapshots."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    plan = sub.add_parser(
        "plan", help="preview an offline migration without changing any paths"
    )
    plan.add_argument("--scope", choices=("homeo-pilot", "homeo", "svd"), required=True)
    execution = sub.add_parser("apply")
    execution.add_argument("plan", type=Path)
    revert = sub.add_parser("rollback")
    revert.add_argument("journal", type=Path)
    sub.add_parser("verify")
    prepare = sub.add_parser("prepare")
    prepare.add_argument("project", choices=(HOME, SV))
    prepare.add_argument("alias")
    sub.add_parser("prepare-sae")
    run = sub.add_parser("ensure-run")
    run.add_argument("project", choices=(HOME, SV))
    args = parser.parse_args()
    if args.command == "plan":
        print(json.dumps(migration_plan(args.scope), indent=2, sort_keys=True))
    elif args.command == "apply":
        apply(args.plan)
    elif args.command == "rollback":
        rollback(args.journal)
    elif args.command == "verify":
        verify_store()
    elif args.command == "prepare":
        prepare_snapshot(args.project, args.alias)
    elif args.command == "prepare-sae":
        prepare_sae()
    else:
        ensure_run(args.project, json.load(sys.stdin))


if __name__ == "__main__":
    main()
