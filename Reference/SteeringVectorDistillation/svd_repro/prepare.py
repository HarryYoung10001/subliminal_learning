"""Prepare the pinned checkout, author files and model snapshots."""

import os
import shutil
import subprocess
import sys
import tomllib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .io import load, sha256, write
from .manifest import ASSETS, CONFIG, ROOT, build_manifest

AUTHOR = "agu18dec/steering_vector_distillation"
SOURCE = "https://github.com/agu18dec/steering-vector-distillation.git"


def checkout():
    path = ROOT / "upstream"
    if not (path / ".git").is_dir():
        subprocess.run(["git", "clone", "--no-checkout", SOURCE, str(path)], check=True)
        subprocess.run(
            ["git", "-C", str(path), "checkout", "--detach", CONFIG["code"]], check=True
        )
    head = subprocess.check_output(
        ["git", "-C", str(path), "rev-parse", "HEAD"], text=True
    ).strip()
    changes = subprocess.check_output(
        ["git", "-C", str(path), "diff", "HEAD", "--name-only"], text=True
    )
    if head != CONFIG["code"] or changes:
        raise RuntimeError("Upstream checkout does not match the pinned clean commit.")
    return path


def bootstrap():
    pinned = checkout()
    tools = ROOT / ".bootstrap"
    uv = tools / "bin/uv"
    env = dict(
        os.environ,
        UV_PYTHON_INSTALL_DIR=str(ROOT / ".python"),
        UV_PROJECT_ENVIRONMENT=str(ROOT / ".venv"),
        UV_LINK_MODE="copy",
    )
    if not uv.is_file():
        subprocess.run(
            [
                os.sys.executable,
                "-m",
                "pip",
                "install",
                "--target",
                str(tools),
                "uv==0.11.14",
            ],
            check=True,
        )
    subprocess.run([uv, "python", "install", "3.12.13"], env=env, check=True)
    shadow = tools / "upstream"
    shadow.mkdir(exist_ok=True)
    shutil.copyfile(pinned / "pyproject.toml", shadow / "pyproject.toml")
    packages = (pinned / "uv.lock").read_text().split("\n[[package]]\n")
    ruff = [
        index
        for index, package in enumerate(packages)
        if package.startswith('name = "ruff"\n')
    ]
    if len(ruff) != 2 or tomllib.loads(packages[ruff[0]]) != tomllib.loads(
        packages[ruff[1]]
    ):
        raise ValueError("Pinned upstream lock has unexpected Ruff entries.")
    packages.pop(ruff[1])
    (shadow / "uv.lock").write_text("\n[[package]]\n".join(packages))
    subprocess.run(
        [
            uv,
            "sync",
            "--project",
            shadow,
            "--frozen",
            "--python",
            "3.12.13",
            "--extra",
            "dev",
            "--no-install-project",
        ],
        env=env,
        check=True,
    )
    python = ROOT / ".venv/bin/python"
    subprocess.run(
        [uv, "pip", "install", "--python", python, "--no-deps", "-e", pinned],
        env=env,
        check=True,
    )
    subprocess.run(
        [
            uv,
            "pip",
            "install",
            "--python",
            python,
            "pytest==8.4.2",
            "anthropic==0.71.0",
        ],
        env=env,
        check=True,
    )
    lock = ROOT / "configs/environment.lock.txt"
    packages = subprocess.check_output(
        [uv, "pip", "freeze", "--python", python], text=True, env=env
    )
    lock.write_text(
        "\n".join(line for line in packages.splitlines() if not line.startswith("-e "))
        + "\n"
    )


def author_files():
    from huggingface_hub import snapshot_download

    assets = {
        task.params["asset"]
        for task in build_manifest().values()
        if task.params.get("asset")
    }
    assets |= {
        "datasets/baseline/cat_qwen25_7b/filtered/manifest.json",
        "datasets/steered/v_teacher_sufficiency_qwen2.5-7b_L23_a6_30k_numbers.jsonl",
    }
    snapshot_download(
        AUTHOR,
        repo_type="dataset",
        revision=CONFIG["assets"],
        local_dir=ASSETS,
        allow_patterns=sorted(assets),
        max_workers=6,
    )
    index = ROOT / "inputs/author.lock.json"
    frozen = load(ROOT / "configs/inputs.lock.json")
    if frozen["author_revision"] != CONFIG["assets"]:
        raise ValueError("Pinned public asset revision did not match the input lock.")
    previous = frozen["files"]
    if index.is_file() and load(index) != previous:
        raise ValueError("Local public asset manifest did not match the input lock.")
    hashes = {name: sha256(ASSETS / name) for name in sorted(assets)}
    if any(
        hashes.get(name) != value for name, value in previous.items() if name in hashes
    ):
        raise ValueError("An author asset changed against the recorded checksum.")
    write(index, hashes)


def auxiliary(name):
    if name == "sae":
        subprocess.run(
            [
                sys.executable,
                str(ROOT.parents[1] / "tools/model_store.py"),
                "prepare-sae",
            ],
            cwd=ROOT,
            check=True,
        )
        return
    from huggingface_hub import hf_hub_download

    repo, repo_type, revision, file = CONFIG["auxiliary_inputs"][name]
    dest = ROOT / "inputs" / name
    lock = dest / ".svd-input.json"
    path = dest / file
    if not path.is_file():
        path = Path(
            hf_hub_download(
                repo, file, repo_type=repo_type, revision=revision, local_dir=dest
            )
        )
    data = {
        "repo": repo,
        "revision": revision,
        "filename": file,
        "sha256": sha256(path),
    }
    expected = load(ROOT / "configs/inputs.lock.json")["auxiliary"][name]
    if expected != data or (lock.is_file() and load(lock) != data):
        raise ValueError(f"Pinned {name} input changed against the recorded checksum.")
    write(lock, data)


def model(alias):
    subprocess.run(
        [
            sys.executable,
            str(ROOT.parents[1] / "tools/model_store.py"),
            "prepare",
            ROOT.name,
            alias,
        ],
        cwd=ROOT,
        check=True,
    )


def prepare(aliases, extra=()):
    checkout()
    author_files()
    for name in extra:
        auxiliary(name)

    def attempt(alias):
        try:
            model(alias)
            return f"{alias}: ready"
        except (OSError, ValueError, subprocess.CalledProcessError) as error:
            response = getattr(error, "response", None)
            code = getattr(response, "status_code", None)
            print(
                f"{alias}: {type(error).__name__}"
                + (f" (HTTP {code})" if code else ""),
                flush=True,
            )
            return None

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(attempt, aliases))
    for result in results:
        if result:
            print(result)
    return all(results)
