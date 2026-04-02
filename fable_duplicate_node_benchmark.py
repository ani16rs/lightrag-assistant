"""
Fable-based duplicate-node benchmark for LightRAG graph optimization.

Usage:
    python fable_duplicate_node_benchmark.py --mode forced
    python fable_duplicate_node_benchmark.py --mode natural

Modes:
    forced  - Templated fact-lines where only the alias token changes.
              Guarantees structurally equivalent duplicate nodes.
    natural - Short fable paragraphs with synonym variations.
              Realistic extraction; duplicates depend on LLM output.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
from datetime import datetime, timezone
from typing import Any

from configs import WORKING_DIR
from gfm import GraphFoundationModel
from graph_optimizer import (
    _node_neighborhood_signature,
    find_structurally_equivalent_pairs,
    load_graph,
    run_optimization,
)
from utils import _require_openai_api_key


REPORT_FILENAME = "fable_duplicate_node_metrics.json"


# ---------------------------------------------------------------------------
# Forced mode: Rumpelstiltskin with templated facts.
# True aliases: "Little Man" = "Rumpelstiltskin", "Maiden" = "Queen"
#
# CRITICAL: Each variant is fully self-contained — it uses ONLY its own
# alias for the target entity.  All *other* entity names (anchors) are
# identical across variants so the extractor gives each alias the same
# neighbor set.  No two variants share the alias token, preventing
# LightRAG from merging edges onto one node and inflating its neighbors.
# ---------------------------------------------------------------------------
FORCED_VARIANTS: list[tuple[str, str]] = [
    (
        "forced_little_man",
        "Little Man spun Straw into Gold for Maiden in Castle. "
        "Little Man made a Deal with Maiden in Castle. "
        "Little Man demanded Baby from Maiden. "
        "King locked Maiden in Castle.",
    ),
    (
        "forced_rumpelstiltskin",
        "Rumpelstiltskin spun Straw into Gold for Maiden in Castle. "
        "Rumpelstiltskin made a Deal with Maiden in Castle. "
        "Rumpelstiltskin demanded Baby from Maiden. "
        "King locked Maiden in Castle.",
    ),
]


# ---------------------------------------------------------------------------
# Natural mode: Rumpelstiltskin told in prose with alias variations.
# Each variant is self-contained and uses only ONE alias for the character.
# Anchor entities (Maiden, King, Castle, Straw, Gold, Baby, Deal) stay fixed.
# ---------------------------------------------------------------------------
NATURAL_VARIANTS: list[tuple[str, str]] = [
    (
        "natural_a_little_man",
        "A little man appeared in the Castle and offered to help the Maiden. "
        "The little man spun Straw into Gold for the Maiden overnight. "
        "The little man struck a Deal with the Maiden for her firstborn Baby. "
        "The King was pleased and kept the Maiden in the Castle.",
    ),
    (
        "natural_b_rumpelstiltskin",
        "Rumpelstiltskin appeared in the Castle and offered to help the Maiden. "
        "Rumpelstiltskin spun Straw into Gold for the Maiden overnight. "
        "Rumpelstiltskin struck a Deal with the Maiden for her firstborn Baby. "
        "The King was pleased and kept the Maiden in the Castle.",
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


def _graph_snapshot(working_dir: str) -> dict[str, Any]:
    graph = load_graph(working_dir)
    pairs = find_structurally_equivalent_pairs(graph)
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
    pre: dict[str, Any],
    post: dict[str, Any],
    working_dir: str,
) -> dict[str, Any]:
    removed_nodes = pre["nodes"] - post["nodes"]
    compression_rate = (removed_nodes / pre["nodes"] * 100.0) if pre["nodes"] else 0.0
    merged_aliases = _extract_merged_aliases_from_graph(working_dir)
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "mode": mode,
        "working_dir": working_dir,
        "dataset": "Rumpelstiltskin",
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
    parser = argparse.ArgumentParser(
        description="Fable duplicate-node benchmark for graph optimizer."
    )
    parser.add_argument(
        "--mode",
        choices=["forced", "natural"],
        default="forced",
        help="forced = templated facts (guaranteed duplicates); "
        "natural = prose fable paragraphs (realistic extraction).",
    )
    args = parser.parse_args()
    mode: str = args.mode

    _require_openai_api_key()

    variants = FORCED_VARIANTS if mode == "forced" else NATURAL_VARIANTS

    working_dir = WORKING_DIR
    print(f"[Benchmark] Mode: {mode}")
    print(f"[Benchmark] Resetting working directory: {working_dir}")
    _reset_working_dir(working_dir)

    print(f"[Benchmark] Seeding {len(variants)} variant(s)...")
    await _seed_variants(working_dir, variants)

    _dump_node_signatures(working_dir)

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

    report = _build_report(mode, pre, post, working_dir)
    report_path = os.path.join(working_dir, REPORT_FILENAME)
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"[Benchmark] Metrics written to: {report_path}")


if __name__ == "__main__":
    asyncio.run(main())
