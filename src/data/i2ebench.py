from __future__ import annotations

import csv
import json
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
METADATA_EXTENSIONS = {".json", ".jsonl", ".csv", ".tsv"}

KNOWN_DIMENSIONS = [
    "BGReplacement",
    "ColorAlteration",
    "Counting",
    "Deblurring",
    "DirectionPerception",
    "HazeRemoval",
    "Lowlight",
    "NoiseRemoval",
    "ObjectRemoval",
    "RainRemoval",
    "RegionAccuracy",
    "Replacement",
    "ShadowRemoval",
    "SnowRemoval",
    "StyleAlteration",
    "WatermarkRemoval",
]

IMAGE_KEYS = [
    "image_path",
    "input_image_path",
    "source_image_path",
    "original_image_path",
    "image",
    "input_image",
    "source_image",
    "original_image",
    "ori_image",
    "img_path",
    "img",
    "path",
    "file",
    "filename",
    "name",
]

INSTRUCTION_KEYS = [
    "instruction",
    "edit_instruction",
    "editing_instruction",
    "original_instruction",
    "ori_instruction",
    "ori_exp",
    "diverse_instruction",
    "div_exp",
    "prompt",
    "edit_prompt",
    "text",
]

DIMENSION_KEYS = ["dimension", "edit_dimension", "task_dimension"]
CATEGORY_KEYS = ["category", "type", "edit_type", "task_type", "object_type"]
ID_KEYS = ["sample_id", "id", "uid", "image_id", "instance_id", "name"]


@dataclass(frozen=True)
class I2ERecord:
    sample_id: str
    image_path: Path
    instruction: str
    dimension: str | None = None
    category: str | None = None
    metadata_path: Path | None = None
    output_filename: str | None = None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["image_path"] = str(self.image_path)
        data["metadata_path"] = str(self.metadata_path) if self.metadata_path else None
        return data


def find_editdata_roots(root: str | Path) -> list[Path]:
    root = Path(root)
    candidates: list[Path] = []
    if root.name == "EditData":
        candidates.append(root)
    if (root / "EditData").is_dir():
        candidates.append(root / "EditData")
    for path in root.rglob("EditData"):
        if ".git" in path.parts:
            continue
        if path.is_dir():
            candidates.append(path)
    return sorted(set(candidates))


def find_image_files(root: str | Path) -> list[Path]:
    root = Path(root)
    if not root.exists():
        return []
    return sorted(
        path
        for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS and ".git" not in path.parts
    )


def find_metadata_files(root: str | Path) -> list[Path]:
    root = Path(root)
    if not root.exists():
        return []
    return sorted(
        path
        for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in METADATA_EXTENSIONS and ".git" not in path.parts
    )


def discover_dimensions(root: str | Path) -> list[str]:
    root = Path(root)
    found: set[str] = set()
    for path in root.rglob("*"):
        if path.is_dir() and path.name in KNOWN_DIMENSIONS:
            found.add(path.name)
    return sorted(found)


def _as_text(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        value = value.strip()
        return value or None
    if isinstance(value, (int, float)):
        return str(value)
    return None


def _first_value(mapping: dict[str, Any], keys: Iterable[str]) -> Any:
    lower_to_key = {str(key).lower(): key for key in mapping.keys()}
    for key in keys:
        actual = lower_to_key.get(key.lower())
        if actual is not None:
            return mapping.get(actual)
    return None


def _flatten_json(obj: Any, parent_key: str | None = None) -> list[dict[str, Any]]:
    if isinstance(obj, list):
        out: list[dict[str, Any]] = []
        for item in obj:
            out.extend(_flatten_json(item, parent_key=parent_key))
        return out
    if not isinstance(obj, dict):
        if parent_key and isinstance(obj, str):
            return [{"key": parent_key, "instruction": obj}]
        return []

    list_like_keys = ["data", "samples", "records", "items", "annotations", "instances", "images"]
    for key in list_like_keys:
        value = _first_value(obj, [key])
        if isinstance(value, list):
            return _flatten_json(value)

    entries: list[dict[str, Any]] = []
    for key, value in obj.items():
        if isinstance(value, dict):
            merged = dict(value)
            merged.setdefault("key", key)
            entries.append(merged)
        elif isinstance(value, str) and _looks_like_image_ref(key):
            entries.append({"image": key, "instruction": value})
    if entries:
        return entries
    return [obj]


def _read_metadata(path: Path) -> list[dict[str, Any]]:
    suffix = path.suffix.lower()
    try:
        if suffix == ".jsonl":
            rows = []
            with path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    line = line.strip()
                    if line:
                        obj = json.loads(line)
                        if isinstance(obj, dict):
                            rows.append(obj)
            return rows
        if suffix == ".json":
            with path.open("r", encoding="utf-8") as handle:
                return _flatten_json(json.load(handle))
        if suffix in {".csv", ".tsv"}:
            delimiter = "\t" if suffix == ".tsv" else ","
            with path.open("r", encoding="utf-8", newline="") as handle:
                return [dict(row) for row in csv.DictReader(handle, delimiter=delimiter)]
    except Exception as exc:
        warnings.warn(f"Could not parse metadata file {path}: {exc}")
    return []


def _looks_like_image_ref(value: Any) -> bool:
    text = _as_text(value)
    if not text:
        return False
    return Path(text).suffix.lower() in IMAGE_EXTENSIONS


def _dimension_from_path(path: Path) -> str | None:
    for part in path.parts:
        if part in KNOWN_DIMENSIONS:
            return part
    return None


def _find_instruction(entry: dict[str, Any]) -> str:
    value = _first_value(entry, INSTRUCTION_KEYS)
    text = _as_text(value)
    if text:
        return text
    for key, value in entry.items():
        key_l = str(key).lower()
        if any(token in key_l for token in ["instruction", "prompt", "edit"]):
            text = _as_text(value)
            if text:
                return text
    return ""


def _find_dimension(entry: dict[str, Any], fallback_path: Path | None = None) -> str | None:
    if fallback_path:
        path_dimension = _dimension_from_path(fallback_path)
        if path_dimension:
            return path_dimension
    value = _first_value(entry, DIMENSION_KEYS)
    text = _as_text(value)
    if text:
        return text
    return None


def _find_category(entry: dict[str, Any], dimension: str | None = None) -> str | None:
    value = _first_value(entry, CATEGORY_KEYS)
    text = _as_text(value)
    if text and text != dimension:
        return text
    return None


def _find_sample_id(entry: dict[str, Any], image_path: Path | None, index: int) -> str:
    value = _first_value(entry, ID_KEYS)
    text = _as_text(value)
    if text:
        return text
    key_text = _as_text(entry.get("key"))
    if key_text:
        return Path(key_text).stem
    if image_path:
        return image_path.stem
    return f"sample_{index:06d}"


def _image_refs_from_entry(entry: dict[str, Any]) -> list[str]:
    refs: list[str] = []
    for key in IMAGE_KEYS:
        value = _first_value(entry, [key])
        text = _as_text(value)
        if text:
            refs.append(text)
    key_text = _as_text(entry.get("key"))
    if key_text:
        refs.append(key_text)
    return refs


def _build_image_index(images: Iterable[Path]) -> dict[str, list[Path]]:
    index: dict[str, list[Path]] = {}
    for image in images:
        keys = {image.name, image.stem, str(image)}
        keys.update(str(part) for part in image.parts[-3:])
        for key in keys:
            index.setdefault(key.lower(), []).append(image)
    return index


def _resolve_image(
    refs: Iterable[str],
    metadata_path: Path,
    dataset_root: Path,
    image_index: dict[str, list[Path]],
    dimension: str | None,
) -> Path | None:
    candidates: list[Path] = []
    for ref in refs:
        ref_path = Path(ref)
        if ref_path.is_absolute():
            candidates.append(ref_path)
        candidates.append(metadata_path.parent / ref_path)
        candidates.append(dataset_root / ref_path)
        candidates.append(dataset_root / "EditData" / ref_path)
        if dimension:
            candidates.append(dataset_root / "EditData" / dimension / ref_path)
        for candidate in candidates:
            if candidate.is_file() and candidate.suffix.lower() in IMAGE_EXTENSIONS:
                return candidate.resolve()
        for key in [ref, ref_path.name, ref_path.stem]:
            matches = image_index.get(key.lower(), [])
            if dimension:
                matches = [path for path in matches if dimension in path.parts] or matches
            if matches:
                return matches[0].resolve()
    return None


def load_i2ebench_records(root: str | Path, dimensions: Iterable[str] | None = None) -> list[I2ERecord]:
    root = Path(root).resolve()
    allowed_dims = set(dimensions) if dimensions else None
    search_roots = find_editdata_roots(root) or [root]
    all_images: list[Path] = []
    for search_root in search_roots:
        all_images.extend(find_image_files(search_root))
    all_images = sorted(set(all_images))
    image_index = _build_image_index(all_images)

    records: list[I2ERecord] = []
    seen: set[tuple[str, str]] = set()
    metadata_files: list[Path] = []
    for search_root in search_roots:
        metadata_files.extend(find_metadata_files(search_root))

    for metadata_path in sorted(set(metadata_files)):
        entries = _read_metadata(metadata_path)
        if not entries:
            continue
        for entry_idx, entry in enumerate(entries):
            dimension = _find_dimension(entry, metadata_path)
            if allowed_dims and dimension not in allowed_dims:
                continue
            image_path = _resolve_image(
                _image_refs_from_entry(entry),
                metadata_path=metadata_path,
                dataset_root=root,
                image_index=image_index,
                dimension=dimension,
            )
            if image_path is None:
                continue
            instruction = _find_instruction(entry)
            sample_id = _find_sample_id(entry, image_path, len(records) + entry_idx)
            key = (str(image_path), instruction)
            if key in seen:
                continue
            seen.add(key)
            records.append(
                I2ERecord(
                    sample_id=sample_id,
                    image_path=image_path,
                    instruction=instruction,
                    dimension=dimension,
                    category=_find_category(entry, dimension),
                    metadata_path=metadata_path,
                )
            )

    if records:
        return sorted(records, key=lambda rec: ((rec.dimension or ""), str(rec.image_path), rec.instruction))

    fallback_records = []
    for idx, image_path in enumerate(all_images):
        dimension = _dimension_from_path(image_path)
        if allowed_dims and dimension not in allowed_dims:
            continue
        fallback_records.append(
            I2ERecord(
                sample_id=image_path.stem,
                image_path=image_path.resolve(),
                instruction="",
                dimension=dimension,
                category=dimension,
                metadata_path=None,
            )
        )
    return sorted(fallback_records, key=lambda rec: ((rec.dimension or ""), str(rec.image_path)))
