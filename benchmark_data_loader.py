"""Loader and validator for external benchmark data stored in benchmark_data/*.json.

Each JSON file contains a list of benchmark items.  Every item has two text
variants (forced and natural) that differ only in the aliased entity names,
plus ground-truth alias pairs used to compute ER metrics.

Usage::

    from benchmark_data_loader import load_items, load_item_by_id

    items = load_items()                       # all 100
    items = load_items(category="mythology")   # just one category
    item  = load_item_by_id("mythology_001")   # single item by id
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

BENCHMARK_DATA_DIR = Path(__file__).resolve().parent / "benchmark_data"

MIN_ALIAS_PAIRS = 1
MAX_ALIAS_PAIRS = 6
REQUIRED_VARIANTS = 2


@dataclass
class BenchmarkItem:
    id: str
    category: str
    title: str
    alias_pairs: list[tuple[str, str]]
    forced_variants: list[tuple[str, str]]
    natural_variants: list[tuple[str, str]]

    @property
    def expected_alias_pairs(self) -> set[frozenset[str]]:
        return {frozenset(pair) for pair in self.alias_pairs}


class DataValidationError(Exception):
    """Raised when a benchmark data item fails schema validation."""


def _validate_raw_item(raw: dict[str, Any], source_file: str) -> None:
    """Raise *DataValidationError* if *raw* violates the expected schema."""
    required_keys = {"id", "category", "title", "alias_pairs",
                     "forced_variants", "natural_variants"}
    missing = required_keys - raw.keys()
    if missing:
        raise DataValidationError(
            f"[{source_file}] item {raw.get('id', '???')}: "
            f"missing keys {sorted(missing)}"
        )

    n_pairs = len(raw["alias_pairs"])
    if not (MIN_ALIAS_PAIRS <= n_pairs <= MAX_ALIAS_PAIRS):
        raise DataValidationError(
            f"[{source_file}] item {raw['id']}: "
            f"expected {MIN_ALIAS_PAIRS}-{MAX_ALIAS_PAIRS} alias pairs, got {n_pairs}"
        )

    for pair in raw["alias_pairs"]:
        if not (isinstance(pair, list) and len(pair) == 2):
            raise DataValidationError(
                f"[{source_file}] item {raw['id']}: "
                f"alias_pairs entries must be [str, str], got {pair!r}"
            )

    for field_name in ("forced_variants", "natural_variants"):
        variants = raw[field_name]
        if len(variants) != REQUIRED_VARIANTS:
            raise DataValidationError(
                f"[{source_file}] item {raw['id']}: "
                f"{field_name} must have exactly {REQUIRED_VARIANTS} entries, "
                f"got {len(variants)}"
            )
        for v in variants:
            if not (isinstance(v, list) and len(v) == 2):
                raise DataValidationError(
                    f"[{source_file}] item {raw['id']}: "
                    f"{field_name} entries must be [name, text], got {v!r}"
                )


def _parse_item(raw: dict[str, Any]) -> BenchmarkItem:
    return BenchmarkItem(
        id=raw["id"],
        category=raw["category"],
        title=raw["title"],
        alias_pairs=[tuple(p) for p in raw["alias_pairs"]],
        forced_variants=[tuple(v) for v in raw["forced_variants"]],
        natural_variants=[tuple(v) for v in raw["natural_variants"]],
    )


def _load_json_file(path: Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise DataValidationError(
            f"{path.name}: top-level value must be a JSON array"
        )
    return data


def load_items(
    category: str | None = None,
    *,
    data_dir: Path = BENCHMARK_DATA_DIR,
) -> list[BenchmarkItem]:
    """Load benchmark items, optionally filtering by *category*.

    When *category* is ``None`` every JSON file in *data_dir* is loaded.
    When *category* is given (e.g. ``"mythology"``), only
    ``<data_dir>/<category>.json`` is loaded.
    """
    if category is not None:
        target = data_dir / f"{category}.json"
        if not target.exists():
            raise FileNotFoundError(
                f"No data file for category {category!r}: {target}"
            )
        files = [target]
    else:
        files = sorted(data_dir.glob("*.json"))

    items: list[BenchmarkItem] = []
    seen_ids: set[str] = set()
    for fp in files:
        for raw in _load_json_file(fp):
            _validate_raw_item(raw, fp.name)
            if raw["id"] in seen_ids:
                raise DataValidationError(
                    f"Duplicate item id {raw['id']!r} "
                    f"(second occurrence in {fp.name})"
                )
            seen_ids.add(raw["id"])
            items.append(_parse_item(raw))
    return items


def load_item_by_id(
    item_id: str,
    *,
    data_dir: Path = BENCHMARK_DATA_DIR,
) -> BenchmarkItem:
    """Load a single item by its unique *item_id*.

    Searches all JSON files in *data_dir*.  Raises ``KeyError`` if not found.
    """
    for fp in sorted(data_dir.glob("*.json")):
        for raw in _load_json_file(fp):
            if raw.get("id") == item_id:
                _validate_raw_item(raw, fp.name)
                return _parse_item(raw)
    raise KeyError(f"No benchmark item with id {item_id!r}")


def list_categories(*, data_dir: Path = BENCHMARK_DATA_DIR) -> list[str]:
    """Return sorted list of category names (stem of each JSON file)."""
    return sorted(p.stem for p in data_dir.glob("*.json"))
