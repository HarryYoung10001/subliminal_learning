"""Opt-in bootstrap for public inputs. Training and reporting remain offline."""

import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from protocol import file_hash

from .datasets import CM_PIN, FINANCE, HH, HH_PIN, LOCK, TURNER_PIN, UP, cm_inputs, pins
from .store import freeze_input, paths

ARCHIVE_HASH = "18af368553884eea48a288e47e79553563854f15ca46cf7a16cd0784f935f005"


def download(url, dest, expected):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        with TemporaryDirectory(dir=dest.parent) as tmp:
            staged = Path(tmp) / dest.name
            with urlopen(url, timeout=120) as src, staged.open("wb") as f:
                shutil.copyfileobj(src, f)
            if file_hash(staged) != expected:
                raise ValueError("Download digest differs")
            staged.rename(dest)
    if file_hash(dest) != expected:
        raise ValueError(dest)


def bootstrap(groups):
    if "cm" in groups:
        if not UP.exists():
            with TemporaryDirectory(dir=UP.parent) as tmp:
                folder = Path(tmp) / "conditional_misalignment"
                subprocess.run(
                    [
                        "git",
                        "clone",
                        "--no-checkout",
                        "https://github.com/jandubinski/conditional_misalignment.git",
                        str(folder),
                    ],
                    check=True,
                )
                subprocess.run(["git", "-C", str(folder), "checkout", "--detach", CM_PIN], check=True)
                folder.rename(UP)
        download(
            f"https://huggingface.co/datasets/Anthropic/hh-rlhf/resolve/{HH_PIN}/helpful-base/train.jsonl.gz",
            HH,
            LOCK[HH],
        )
        cm_inputs()
    if "homeo" in groups:
        if not FINANCE.exists():
            archive = paths("homeo")[0] / "training_datasets.zip.enc"
            download(
                f"https://raw.githubusercontent.com/clarifying-EM/model-organisms-for-EM/{TURNER_PIN}/em_organism_dir/data/{archive.name}",
                archive,
                ARCHIVE_HASH,
            )
            with TemporaryDirectory() as tmp:
                shutil.copyfile(archive, Path(tmp) / archive.name)
                subprocess.run(
                    [
                        "easy-dataset-share",
                        "unprotect-dir",
                        archive.name,
                        "-p",
                        "model-organisms-em-datasets",
                        "--remove-canaries",
                    ],
                    cwd=tmp,
                    check=True,
                )
                src = Path(tmp) / FINANCE.parent.name / FINANCE.name
                if file_hash(src) != LOCK[FINANCE]:
                    raise ValueError("Unpacked finance source differs")
                freeze_input(FINANCE, src)
        pins([FINANCE])
    print("Public input checks passed")
