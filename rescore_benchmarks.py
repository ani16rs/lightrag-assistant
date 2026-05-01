"""
Retroactively re-score all archived benchmark JSON files using the fixed
_normalize_pair logic (strips leading articles: the/a/an).

Usage:
    python rescore_benchmarks.py                    # re-score everything
    python rescore_benchmarks.py --category history # re-score one category
    python rescore_benchmarks.py --dry-run          # print diffs without writing

Output: prints a per-file before/after F1 table, then writes updated JSON in place.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

from benchmark_data_loader import load_item_by_id

BENCHMARKS_ROOT = Path(__file__).resolve().parent / "benchmarks"


# ---------------------------------------------------------------------------
# Normalisation (mirrors the fixed logic in duplicate_node_benchmark.py)
# ---------------------------------------------------------------------------

def _norm(s: str) -> str:
    s = s.strip().lower()
    return re.sub(r"^(the|a|an)\s+", "", s)


def _normalize_pair(a: str, b: str) -> frozenset[str]:
    return frozenset({_norm(a), _norm(b)})


# ---------------------------------------------------------------------------
# ER metric computation (same logic as duplicate_node_benchmark.py)
# ---------------------------------------------------------------------------

def _compute_er_metrics(
    merged_aliases: list[dict[str, str]],
    expected_pairs: set[frozenset[str]],
) -> dict[str, Any]:
    predicted = {
        _normalize_pair(m["kept_node"], m["merged_alias"])
        for m in merged_aliases
    }
    expected_norm = {
        frozenset({_norm(s) for s in pair})
        for pair in expected_pairs
    }

    tp = len(predicted & expected_norm)
    fp = len(predicted - expected_norm)
    fn = len(expected_norm - predicted)

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall    = tp / (tp + fn) if (tp + fn) else 0.0
    f1        = (2 * precision * recall / (precision + recall)
                 if (precision + recall) else 0.0)

    missed   = [sorted(p) for p in (expected_norm - predicted)]
    spurious = [sorted(p) for p in (predicted - expected_norm)]

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(precision, 4),
        "recall":    round(recall,    4),
        "f1":        round(f1,        4),
        "missed_pairs":    missed,
        "spurious_merges": spurious,
    }


# ---------------------------------------------------------------------------
# Item-id extraction from filename
# ---------------------------------------------------------------------------
# Files are named like:
#   duplicate_node_metrics_history_001_relaxed_20260416_221730.json
#   duplicate_node_metrics_rumpelstiltskin_relaxed_20260414_025904.json
#   fable_duplicate_node_metrics_wizard_of_oz_strict_20260414_025904.json
#
# Strategy: strip the known prefix/suffix tokens and recover the id.

_STRATEGY_TOKENS = {"relaxed", "strict"}
_MODE_TOKENS     = {"single", "pass", "multi"}   # parts of folder name, not filename


def _extract_item_id(filename: str) -> str | None:
    stem = Path(filename).stem
    # strip leading "fable_duplicate_node_metrics_" or "duplicate_node_metrics_"
    for prefix in ("fable_duplicate_node_metrics_", "duplicate_node_metrics_"):
        if stem.startswith(prefix):
            stem = stem[len(prefix):]
            break

    # stem now looks like: history_001_relaxed_20260416_221730
    # or: rumpelstiltskin_relaxed_20260414_025904
    # or: wizard_of_oz_strict_20260414_025904
    # Split and strip trailing: <strategy>_<date>_<time>
    parts = stem.split("_")
    # Walk from the end: drop timestamp (6-digit time), date (8-digit), strategy token
    while parts:
        last = parts[-1]
        if re.fullmatch(r"\d{6}", last) or re.fullmatch(r"\d{8}", last) or last in _STRATEGY_TOKENS:
            parts.pop()
        else:
            break
    return "_".join(parts) if parts else None


# ---------------------------------------------------------------------------
# Main re-scoring logic
# ---------------------------------------------------------------------------

def rescore_file(
    path: Path,
    *,
    dry_run: bool = False,
    verbose: bool = True,
) -> tuple[float, float] | None:
    """Re-score one JSON file.  Returns (old_f1, new_f1) or None on error."""
    with open(path, encoding="utf-8") as f:
        data = json.load(f)

    merged_aliases = data.get("details", {}).get("merged_aliases", [])
    old_er = data.get("er_metrics", {})
    old_f1 = old_er.get("f1", 0.0)

    item_id = _extract_item_id(path.name)
    if not item_id:
        if verbose:
            print(f"  [SKIP] Could not extract item id from {path.name}")
        return None

    try:
        bench_item = load_item_by_id(item_id)
    except KeyError:
        if verbose:
            print(f"  [SKIP] Unknown item id {item_id!r} ({path.name})")
        return None

    new_er = _compute_er_metrics(merged_aliases, bench_item.expected_alias_pairs)
    new_f1 = new_er["f1"]

    # Re-attribute channel_metrics (same asymmetric-normalization bug).
    new_channel_metrics = None
    old_channel_metrics = data.get("channel_metrics")
    if old_channel_metrics is not None:
        expected_norm = {
            frozenset({_norm(s) for s in pair})
            for pair in bench_item.expected_alias_pairs
        }
        ch_tp = {"structural": 0, "embedding": 0, "description": 0}
        ch_fp = {"structural": 0, "embedding": 0, "description": 0}
        merges_with_channel = []
        for entry in old_channel_metrics.get("merges_with_channel", []) or []:
            k = entry.get("kept_node", "")
            r = entry.get("merged_alias", "")
            channels = entry.get("channels", []) or []
            is_tp = _normalize_pair(k, r) in expected_norm
            bucket = ch_tp if is_tp else ch_fp
            for ch in channels:
                if ch in bucket:
                    bucket[ch] += 1
            merges_with_channel.append({
                "kept_node": k,
                "merged_alias": r,
                "channels": list(channels),
                "is_true_positive": is_tp,
            })
        new_channel_metrics = {
            "tp_by_channel": ch_tp,
            "fp_by_channel": ch_fp,
            "merges_with_channel": merges_with_channel,
        }

    changed = new_er != old_er or (
        new_channel_metrics is not None and new_channel_metrics != old_channel_metrics
    )
    delta = round(new_f1 - old_f1, 6)

    if verbose:
        if delta > 0:
            marker = "+"
        elif delta < 0:
            marker = "-"
        elif changed:
            marker = "~"   # lists changed but F1 unchanged
        else:
            marker = " "
        tag = f"F1 {old_f1:.4f} → {new_f1:.4f}  (Δ{delta:+.4f})"
        print(f"  [{marker}] {item_id:<35s}  {tag}")

    if changed and not dry_run:
        data["er_metrics"] = new_er
        if new_channel_metrics is not None:
            data["channel_metrics"] = new_channel_metrics
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

    return old_f1, new_f1


def main() -> None:
    parser = argparse.ArgumentParser(description="Re-score archived benchmark JSON files.")
    parser.add_argument("--category", help="Limit to one category (e.g. history)")
    parser.add_argument("--dry-run", action="store_true", help="Print diffs without writing")
    args = parser.parse_args()

    if args.category:
        search_roots = [BENCHMARKS_ROOT / args.category]
    else:
        search_roots = [BENCHMARKS_ROOT]

    json_files = sorted(
        p for root in search_roots
        for p in root.rglob("duplicate_node_metrics_*.json")
    )

    if not json_files:
        print("No benchmark JSON files found.")
        sys.exit(0)

    print(f"Re-scoring {len(json_files)} file(s)  {'[DRY RUN]' if args.dry_run else ''}\n")

    results: list[tuple[float, float]] = []
    for path in json_files:
        rel = path.relative_to(BENCHMARKS_ROOT.parent)
        category_label = path.parent.parent.name  # e.g. "history"
        pass_label     = path.parent.name          # e.g. "multi_pass"
        print(f"{category_label}/{pass_label}/")
        r = rescore_file(path, dry_run=args.dry_run)
        if r:
            results.append(r)

    if results:
        old_avg = sum(r[0] for r in results) / len(results)
        new_avg = sum(r[1] for r in results) / len(results)
        improved = sum(1 for r in results if r[1] > r[0])
        worsened = sum(1 for r in results if r[1] < r[0])
        print(f"\n{'─'*60}")
        print(f"Files processed : {len(results)}")
        print(f"Improved        : {improved}")
        print(f"Worsened        : {worsened}")
        print(f"Avg F1 before   : {old_avg:.4f}")
        print(f"Avg F1 after    : {new_avg:.4f}  (Δ{new_avg - old_avg:+.4f})")
        if args.dry_run:
            print("\n[DRY RUN] No files were modified.")


if __name__ == "__main__":
    main()
