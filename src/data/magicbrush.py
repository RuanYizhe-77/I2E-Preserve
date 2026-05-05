from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any, Iterable

from PIL import Image

from src.utils.io import relative_to_project, resolve_path

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
METADATA_EXTENSIONS = {".json", ".jsonl", ".csv", ".tsv", ".parquet"}


def find_magicbrush_files(root: str | Path) -> dict[str, list[Path]]:
    root = Path(root)
    images = []
    metadata = []
    if root.exists():
        for path in root.rglob("*"):
            if ".git" in path.parts or not path.is_file():
                continue
            suffix = path.suffix.lower()
            if suffix in IMAGE_EXTENSIONS:
                images.append(path)
            elif suffix in METADATA_EXTENSIONS:
                metadata.append(path)
    return {"images": sorted(images), "metadata": sorted(metadata)}


def _read_json_records(path: Path) -> list[dict[str, Any]]:
    if path.suffix.lower() == ".jsonl":
        rows = []
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    obj = json.loads(line)
                    if isinstance(obj, dict):
                        rows.append(obj)
        return rows
    if path.suffix.lower() == ".json":
        with path.open("r", encoding="utf-8") as handle:
            obj = json.load(handle)
        if isinstance(obj, list):
            return [row for row in obj if isinstance(row, dict)]
        if isinstance(obj, dict):
            if isinstance(obj.get("data"), list):
                return [row for row in obj["data"] if isinstance(row, dict)]
            return [dict(value, sample_id=key) for key, value in obj.items() if isinstance(value, dict)]
    return []


def _read_table_records(path: Path) -> list[dict[str, Any]]:
    suffix = path.suffix.lower()
    if suffix not in {".csv", ".tsv", ".parquet"}:
        return []
    try:
        import pandas as pd
    except ImportError:
        warnings.warn(f"pandas is required to inspect {path}")
        return []
    if suffix == ".parquet":
        frame = pd.read_parquet(path)
    else:
        frame = pd.read_csv(path, sep="\t" if suffix == ".tsv" else ",")
    return frame.to_dict("records")


def read_magicbrush_metadata(root: str | Path) -> list[dict[str, Any]]:
    root = Path(root)
    rows: list[dict[str, Any]] = []
    for path in find_magicbrush_files(root)["metadata"]:
        try:
            if path.suffix.lower() in {".json", ".jsonl"}:
                rows.extend(_read_json_records(path))
            else:
                rows.extend(_read_table_records(path))
        except Exception as exc:
            warnings.warn(f"Could not read MagicBrush metadata {path}: {exc}")
    return rows


def _first(row: dict[str, Any], keys: Iterable[str]) -> Any:
    lower = {str(key).lower(): key for key in row.keys()}
    for key in keys:
        actual = lower.get(key.lower())
        if actual is not None:
            return row.get(actual)
    return None


def _string_or_none(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def resolve_image_ref(ref: Any, root: Path) -> Path | None:
    text = _string_or_none(ref)
    if not text:
        return None
    path = Path(text)
    candidates = [path] if path.is_absolute() else []
    candidates.extend([root / path, root / "images" / path, root / "train" / path, root / "dev" / path])
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    matches = list(root.rglob(path.name))
    for match in matches:
        if match.is_file() and match.suffix.lower() in IMAGE_EXTENSIONS:
            return match.resolve()
    return None


def row_to_magicbrush_record(row: dict[str, Any], root: str | Path, index: int) -> dict[str, Any] | None:
    root = Path(root)
    source = _first(row, ["source_image", "source_img", "input_image", "original_image", "src"])
    target = _first(row, ["target_image", "target_img", "edited_image", "output_image", "dst"])
    instruction = _string_or_none(_first(row, ["instruction", "edit_instruction", "prompt"]))
    source_path = resolve_image_ref(source, root)
    target_path = resolve_image_ref(target, root)
    if source_path is None or target_path is None or not instruction:
        return None
    img_id = _string_or_none(_first(row, ["img_id", "image_id", "id"]))
    turn_id = _string_or_none(_first(row, ["turn_index", "turn_id", "turn"]))
    sample_id = _string_or_none(row.get("sample_id")) or f"{img_id or 'sample'}_{turn_id or index}"
    return {
        "sample_id": sample_id,
        "source_image": relative_to_project(source_path),
        "target_image": relative_to_project(target_path),
        "instruction": instruction,
        "img_id": img_id,
        "turn_id": turn_id,
    }


def load_magicbrush_jsonl(path: str | Path) -> list[dict[str, Any]]:
    records = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if not all(key in obj for key in ["source_image", "target_image", "instruction"]):
                raise ValueError(f"Invalid MagicBrush JSONL record at {path}:{line_no}")
            records.append(obj)
    return records


def load_image(path: str | Path) -> Image.Image:
    return Image.open(resolve_path(path)).convert("RGB")
