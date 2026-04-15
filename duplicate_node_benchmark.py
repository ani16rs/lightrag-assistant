"""
Duplicate-node benchmark for LightRAG graph optimization.

All benchmark data is loaded from JSON files under benchmark_data/.
Each item specifies two text variants whose aliased entity names differ,
plus ground-truth alias pairs for ER evaluation.

Usage:
    python duplicate_node_benchmark.py --item rumpelstiltskin --mode forced --strategy strict
    python duplicate_node_benchmark.py --item wizard_of_oz --mode forced --strategy relaxed --passes 5
    python duplicate_node_benchmark.py --item mythology_001 --mode forced --passes 3
    python duplicate_node_benchmark.py --item news_005 --mode natural

Modes:
    forced  - Templated fact-lines where only the alias token changes.
              Guarantees structurally equivalent duplicate nodes.
    natural - Short prose paragraphs with synonym variations.
              Realistic extraction; duplicates depend on LLM output.

Strategies:
    strict  - Exact neighbor-set equality.
    relaxed - Jaccard similarity threshold with min-shared-neighbor guard.
              Default for items with multiple alias pairs.

Passes:
    1       - Single-pass optimisation (default).
    >1      - Multi-pass: repeat candidate search on the updated graph until
              convergence (zero merges) or the pass cap is reached.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
from datetime import datetime, timezone
from typing import Any

from benchmark_data_loader import load_item_by_id
from configs import WORKING_DIR
from gfm import GraphFoundationModel
from graph_optimizer import (
    GRAPH_FILENAME,
    MIN_SHARED_NEIGHBORS,
    NEIGHBOR_JACCARD_THRESHOLD,
    _node_neighborhood_signature,
    find_structurally_equivalent_pairs,
    load_graph,
    run_optimization,
)
from utils import _require_openai_api_key


REPORT_FILENAME = "duplicate_node_metrics.json"


def _normalize_pair(a: str, b: str) -> frozenset[str]:
    """Canonical form for comparing merge pairs case-insensitively."""
    return frozenset({a.strip().lower(), b.strip().lower()})


def _compute_er_metrics(
    merged_aliases: list[dict[str, str]],
    expected_pairs: set[frozenset[str]],
) -> dict[str, Any]:
    """Compare predicted merges against ground-truth alias pairs.

    Returns dict with tp, fp, fn, precision, recall, f1,
    plus missed_pairs and spurious_merges for diagnostics.
    """
    predicted = {
        _normalize_pair(m["kept_node"], m["merged_alias"])
        for m in merged_aliases
    }
    expected_norm = {
        frozenset({s.lower() for s in pair})
        for pair in expected_pairs
    }

    tp = len(predicted & expected_norm)
    fp = len(predicted - expected_norm)
    fn = len(expected_norm - predicted)

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)
          if (precision + recall) else 0.0)

    missed = [sorted(p) for p in (expected_norm - predicted)]
    spurious = [sorted(p) for p in (predicted - expected_norm)]

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "missed_pairs": missed,
        "spurious_merges": spurious,
    }


def _reset_working_dir(working_dir: str) -> None:
    if os.path.exists(working_dir):
        shutil.rmtree(working_dir)
    os.makedirs(working_dir, exist_ok=True)


def _extract_merged_aliases_from_graph(working_dir: str) -> list[dict[str, str]]:
    graph = load_graph(working_dir)
    merged: list[dict[str, str]] = []
    for node in graph.nodes():
        aliases_raw = graph.nodes[node].get("aliases", "")
        if isinstance(aliases_raw, list):
            aliases = [str(a).strip() for a in aliases_raw if str(a).strip()]
        else:
            aliases = [
                part.strip()
                for part in str(aliases_raw).split(";")
                if part and part.strip()
            ]
        for alias in aliases:
            merged.append({"kept_node": str(node), "merged_alias": alias})
    return sorted(merged, key=lambda item: (item["kept_node"], item["merged_alias"]))


def _dump_node_signatures(working_dir: str) -> None:
    """Print each node's neighborhood signature for debugging."""
    graph = load_graph(working_dir)
    print("[Diagnostics] Node neighborhood signatures:")
    for node in sorted(graph.nodes()):
        sig = _node_neighborhood_signature(graph, str(node))
        print(f"  {node:20s} -> {sorted(sig)}")


def _graph_snapshot(
    working_dir: str,
    *,
    strategy: str = "strict",
    jaccard_threshold: float = NEIGHBOR_JACCARD_THRESHOLD,
    min_shared_neighbors: int = MIN_SHARED_NEIGHBORS,
) -> dict[str, Any]:
    graph = load_graph(working_dir)
    pairs = find_structurally_equivalent_pairs(
        graph,
        strategy=strategy,
        jaccard_threshold=jaccard_threshold,
        min_shared_neighbors=min_shared_neighbors,
    )
    return {
        "nodes": graph.number_of_nodes(),
        "edges": graph.number_of_edges(),
        "num_candidate_pairs": len(pairs),
        "candidate_pairs": pairs,
    }


async def _seed_variants(
    working_dir: str, variants: list[tuple[str, str]]
) -> None:
    rag_model = GraphFoundationModel(working_dir=working_dir)
    await rag_model.initialize()
    for name, text in variants:
        print(f"[Seed] Inserting {name}...")
        await rag_model.insert(text)
        print(f"[Seed] Inserted {name}.")


def _build_report(
    mode: str,
    strategy: str,
    pre: dict[str, Any],
    post: dict[str, Any],
    working_dir: str,
    *,
    dataset_label: str,
    expected_pairs: set[frozenset[str]],
    jaccard_threshold: float = NEIGHBOR_JACCARD_THRESHOLD,
    min_shared_neighbors: int = MIN_SHARED_NEIGHBORS,
    max_passes: int = 1,
    optimization_result: dict[str, Any] | None = None,
) -> dict[str, Any]:
    removed_nodes = pre["nodes"] - post["nodes"]
    compression_rate = (removed_nodes / pre["nodes"] * 100.0) if pre["nodes"] else 0.0
    merged_aliases = _extract_merged_aliases_from_graph(working_dir)
    er_metrics = _compute_er_metrics(merged_aliases, expected_pairs)

    report: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "mode": mode,
        "strategy": strategy,
        "working_dir": working_dir,
        "dataset": dataset_label,
        "metrics": {
            "nodes_before": pre["nodes"],
            "nodes_after": post["nodes"],
            "edges_before": pre["edges"],
            "edges_after": post["edges"],
            "num_candidate_pairs_before": pre["num_candidate_pairs"],
            "num_candidate_pairs_after": post["num_candidate_pairs"],
            "num_merged_pairs": len(merged_aliases),
            "compression_rate_percent": round(compression_rate, 2),
        },
        "er_metrics": er_metrics,
        "details": {
            "candidate_pairs_before": pre["candidate_pairs"],
            "candidate_pairs_after": post["candidate_pairs"],
            "merged_aliases": merged_aliases,
        },
    }
    if strategy == "relaxed":
        report["relaxed_params"] = {
            "jaccard_threshold": jaccard_threshold,
            "min_shared_neighbors": min_shared_neighbors,
        }
    if max_passes > 1 and optimization_result is not None:
        report["max_passes"] = max_passes
        report["total_passes_run"] = optimization_result["total_passes_run"]
        report["converged"] = optimization_result["converged"]
        per_pass_serializable = []
        for pp in optimization_result["per_pass"]:
            per_pass_serializable.append({
                "pass": pp["pass"],
                "nodes_before": pp["nodes_before"],
                "nodes_after": pp["nodes_after"],
                "edges_before": pp["edges_before"],
                "edges_after": pp["edges_after"],
                "num_candidate_pairs": pp["num_candidate_pairs"],
                "num_merges": pp["num_merges"],
                "merged_pairs": [
                    list(pair) for pair in pp["merged_pairs"]
                ],
            })
        report["per_pass"] = per_pass_serializable
    return report


async def main() -> None:
    parser = argparse.ArgumentParser(
        description="Duplicate-node benchmark for graph optimizer."
    )
    parser.add_argument(
        "--item",
        required=True,
        help="Item id from benchmark_data/ JSON files "
        "(e.g. rumpelstiltskin, mythology_001).",
    )
    parser.add_argument(
        "--mode",
        choices=["forced", "natural"],
        default="forced",
        help="forced = templated facts (guaranteed duplicates); "
        "natural = prose paragraphs (realistic extraction).",
    )
    parser.add_argument(
        "--strategy",
        choices=["strict", "relaxed"],
        default="relaxed",
        help="strict = exact neighbor-set match; "
        "relaxed = Jaccard similarity threshold (default).",
    )
    parser.add_argument(
        "--passes",
        type=int,
        default=1,
        help="Max optimization passes (1 = single-pass, >1 = multi-pass "
        "until convergence or cap). Default: 1.",
    )
    args = parser.parse_args()
    mode: str = args.mode
    strategy: str = args.strategy
    max_passes: int = args.passes

    _require_openai_api_key()

    bench_item = load_item_by_id(args.item)
    dataset_label = bench_item.title
    expected_pairs = bench_item.expected_alias_pairs
    variants = (bench_item.forced_variants if mode == "forced"
                else bench_item.natural_variants)
    archive_folder = bench_item.category

    working_dir = WORKING_DIR
    print(
        f"[Benchmark] Dataset: {dataset_label}  Mode: {mode}  "
        f"Strategy: {strategy}  Passes: {max_passes}"
    )
    print(f"[Benchmark] Resetting working directory: {working_dir}")
    _reset_working_dir(working_dir)

    print(f"[Benchmark] Seeding {len(variants)} variant(s)...")
    await _seed_variants(working_dir, variants)

    _dump_node_signatures(working_dir)

    graphml_src = os.path.join(working_dir, GRAPH_FILENAME)
    pre_graphml_tmp = os.path.join(working_dir, "_pre_optimization.graphml")
    if os.path.exists(graphml_src):
        shutil.copy2(graphml_src, pre_graphml_tmp)

    print("[Benchmark] Collecting pre-optimization metrics...")
    pre = _graph_snapshot(working_dir, strategy=strategy)
    if pre["nodes"] == 0:
        raise RuntimeError(
            "Graph is empty after seeding. Verify OPENAI credentials and model access, "
            "then re-run the benchmark."
        )
    print(
        f"[Benchmark] Before optimization: nodes={pre['nodes']} "
        f"edges={pre['edges']} candidates={pre['num_candidate_pairs']}"
    )

    print("[Benchmark] Running optimizer...")
    opt_result = run_optimization(
        working_dir=working_dir, strategy=strategy, max_passes=max_passes,
    )

    print("[Benchmark] Collecting post-optimization metrics...")
    post = _graph_snapshot(working_dir, strategy=strategy)
    print(
        f"[Benchmark] After optimization: nodes={post['nodes']} "
        f"edges={post['edges']} candidates={post['num_candidate_pairs']}"
    )

    report = _build_report(
        mode,
        strategy,
        pre,
        post,
        working_dir,
        dataset_label=dataset_label,
        expected_pairs=expected_pairs,
        max_passes=max_passes,
        optimization_result=opt_result,
    )

    er = report["er_metrics"]
    print(
        f"[Benchmark] ER metrics: P={er['precision']:.2f}  "
        f"R={er['recall']:.2f}  F1={er['f1']:.2f}  "
        f"(TP={er['tp']} FP={er['fp']} FN={er['fn']})"
    )
    if er["missed_pairs"]:
        print(f"[Benchmark] Missed pairs: {er['missed_pairs']}")
    if er["spurious_merges"]:
        print(f"[Benchmark] Spurious merges: {er['spurious_merges']}")

    report_path = os.path.join(working_dir, REPORT_FILENAME)
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"[Benchmark] Metrics written to: {report_path}")

    # Archive to benchmarks/<folder>/<single_pass|multi_pass>/
    benchmarks_root = os.path.join(os.path.dirname(working_dir) or ".", "benchmarks")
    pass_folder = "multi_pass" if max_passes > 1 else "single_pass"
    benchmarks_dir = os.path.join(benchmarks_root, archive_folder, pass_folder)
    os.makedirs(benchmarks_dir, exist_ok=True)

    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    archive_name = f"duplicate_node_metrics_{bench_item.id}_{strategy}_{ts}.json"
    archive_path = os.path.join(benchmarks_dir, archive_name)
    shutil.copy2(report_path, archive_path)
    print(f"[Benchmark] Archived to: {archive_path}")

    if os.path.exists(pre_graphml_tmp):
        pre_graph_archive = os.path.join(
            benchmarks_dir, f"graph_pre_{bench_item.id}_{strategy}_{ts}.graphml"
        )
        shutil.copy2(pre_graphml_tmp, pre_graph_archive)
        os.remove(pre_graphml_tmp)
        print(f"[Benchmark] Pre-optimization graph archived to: {pre_graph_archive}")

    if os.path.exists(graphml_src):
        post_graph_archive = os.path.join(
            benchmarks_dir, f"graph_post_{bench_item.id}_{strategy}_{ts}.graphml"
        )
        shutil.copy2(graphml_src, post_graph_archive)
        print(f"[Benchmark] Post-optimization graph archived to: {post_graph_archive}")


if __name__ == "__main__":
    asyncio.run(main())
