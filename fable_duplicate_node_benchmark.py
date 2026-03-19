"""
Fable-based duplicate-node benchmark for LightRAG graph optimization.

This script:
1) Resets/creates a clean working directory
2) Inserts 3 controlled Tortoise-and-Hare variants
3) Captures pre-optimization graph metrics
4) Runs graph optimization
5) Captures post-optimization metrics
6) Writes a JSON report for baseline comparison
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
from datetime import datetime, timezone
from typing import Any

from configs import WORKING_DIR
from gfm import GraphFoundationModel
from graph_optimizer import (
    find_structurally_equivalent_pairs,
    load_graph,
    run_optimization,
)
from utils import _require_openai_api_key


REPORT_FILENAME = "fable_duplicate_node_metrics.json"


FABLE_VARIANTS = [
    (
        "variant_a_hare_tortoise_race",
        (
            "Hare challenged Tortoise in Race. "
            "Hare ran through Forest in Race. "
            "Hare slept beside Tree during Race. "
            "Tortoise moved steadily through Forest in Race. "
            "Tortoise reached FinishLine in Race. "
            "Moral says steady effort wins."
        ),
    ),
    (
        "variant_b_rabbit_tortoise_race",
        (
            "Rabbit challenged Tortoise in Race. "
            "Rabbit ran through Forest in Race. "
            "Rabbit slept beside Tree during Race. "
            "Tortoise moved steadily through Forest in Race. "
            "Tortoise reached FinishLine in Race. "
            "Moral says steady effort wins."
        ),
    ),
    (
        "variant_c_hare_turtle_contest",
        (
            "Hare challenged Turtle in Contest. "
            "Hare ran through Forest in Contest. "
            "Hare slept beside Tree during Contest. "
            "Turtle moved steadily through Forest in Contest. "
            "Turtle reached FinishLine in Contest. "
            "Moral says steady effort wins."
        ),
    ),
]


def _reset_working_dir(working_dir: str) -> None:
    if os.path.exists(working_dir):
        shutil.rmtree(working_dir)
    os.makedirs(working_dir, exist_ok=True)


def _extract_merged_aliases_from_graph(working_dir: str) -> list[dict[str, str]]:
    graph = load_graph(working_dir)
    merged: list[dict[str, str]] = []
    for node in graph.nodes():
        aliases_raw = graph.nodes[node].get("aliases", "")
        aliases = []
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


def _graph_snapshot(working_dir: str) -> dict[str, Any]:
    graph = load_graph(working_dir)
    pairs = find_structurally_equivalent_pairs(graph)
    return {
        "nodes": graph.number_of_nodes(),
        "edges": graph.number_of_edges(),
        "num_candidate_pairs": len(pairs),
        "candidate_pairs": pairs,
    }


async def _seed_fable_variants(working_dir: str) -> None:
    rag_model = GraphFoundationModel(working_dir=working_dir)
    await rag_model.initialize()
    for name, text in FABLE_VARIANTS:
        print(f"[Seed] Inserting {name}...")
        await rag_model.insert(text)
        print(f"[Seed] Inserted {name}.")


def _build_report(pre: dict[str, Any], post: dict[str, Any], working_dir: str) -> dict[str, Any]:
    removed_nodes = pre["nodes"] - post["nodes"]
    compression_rate = (removed_nodes / pre["nodes"] * 100.0) if pre["nodes"] else 0.0
    merged_aliases = _extract_merged_aliases_from_graph(working_dir)
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "working_dir": working_dir,
        "dataset": "The Tortoise and the Hare (3 controlled variants)",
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
        "details": {
            "candidate_pairs_before": pre["candidate_pairs"],
            "candidate_pairs_after": post["candidate_pairs"],
            "merged_aliases": merged_aliases,
        },
    }


async def main() -> None:
    # LightRAG embedding/extraction path requires OPENAI_API_KEY in env.
    _require_openai_api_key()

    working_dir = WORKING_DIR
    print(f"[Benchmark] Resetting working directory: {working_dir}")
    _reset_working_dir(working_dir)

    print("[Benchmark] Seeding fable variants...")
    await _seed_fable_variants(working_dir)

    print("[Benchmark] Collecting pre-optimization metrics...")
    pre = _graph_snapshot(working_dir)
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
    run_optimization(working_dir=working_dir)

    print("[Benchmark] Collecting post-optimization metrics...")
    post = _graph_snapshot(working_dir)
    print(
        f"[Benchmark] After optimization: nodes={post['nodes']} "
        f"edges={post['edges']} candidates={post['num_candidate_pairs']}"
    )

    report = _build_report(pre, post, working_dir)
    report_path = os.path.join(working_dir, REPORT_FILENAME)
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"[Benchmark] Metrics written to: {report_path}")


if __name__ == "__main__":
    asyncio.run(main())
