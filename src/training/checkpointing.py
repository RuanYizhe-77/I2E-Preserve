from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any


def checkpoint_dir(output_dir: str | Path, step: int) -> Path:
    return Path(output_dir) / f"checkpoint-{int(step):06d}"


def write_train_state(path: str | Path, state: dict[str, Any]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(state, handle, indent=2)
    return path


def update_latest(output_dir: str | Path, ckpt_dir: str | Path) -> None:
    latest = Path(output_dir) / "latest"
    if latest.exists() or latest.is_symlink():
        if latest.is_symlink() or latest.is_file():
            latest.unlink()
        else:
            shutil.rmtree(latest)
    try:
        latest.symlink_to(Path(ckpt_dir).resolve(), target_is_directory=True)
    except OSError:
        shutil.copytree(ckpt_dir, latest)


def resolve_resume_checkpoint(output_dir: str | Path, value: str | None) -> Path | None:
    if not value:
        return None
    if value == "latest":
        candidate = Path(output_dir) / "latest"
    else:
        candidate = Path(value)
        if not candidate.is_absolute():
            candidate = Path(output_dir) / candidate
    return candidate if candidate.exists() else None
