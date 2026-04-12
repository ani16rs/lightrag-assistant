"""
Fable-based duplicate-node benchmark for LightRAG graph optimization.

Usage:
    python fable_duplicate_node_benchmark.py --story rumpelstiltskin --mode forced --strategy strict
    python fable_duplicate_node_benchmark.py --story hansel_and_gretel --mode forced --strategy relaxed
    python fable_duplicate_node_benchmark.py --story wizard_of_oz --mode forced --strategy relaxed --passes 5

Stories:
    rumpelstiltskin   - "Little Man" vs "Rumpelstiltskin" aliases.
    hansel_and_gretel  - "Witch" vs "Old Woman" aliases.
    cinderella         - "Fairy Godmother" vs "Magical Woman" aliases.
    wizard_of_oz       - 3 alias pairs, ~20-30 nodes. Strict should miss all;
                         relaxed should find them.

Modes:
    forced  - Templated fact-lines where only the alias token changes.
              Guarantees structurally equivalent duplicate nodes.
    natural - Short fable paragraphs with synonym variations.
              Realistic extraction; duplicates depend on LLM output.

Strategies:
    strict  - Exact neighbor-set equality (original behaviour).
    relaxed - Jaccard similarity threshold with min-shared-neighbor guard.

Passes:
    1       - Single-pass optimisation (default, original behaviour).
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


REPORT_FILENAME = "fable_duplicate_node_metrics.json"


# ---------------------------------------------------------------------------
# Story registry.
#
# Each entry maps a story id to (forced_variants, natural_variants).
#
# CRITICAL: Each variant is fully self-contained — it uses ONLY its own
# alias for the target entity.  All *other* entity names (anchors) are
# identical across variants so the extractor gives each alias the same
# neighbor set.  No two variants share the alias token, preventing
# LightRAG from merging edges onto one node and inflating its neighbors.
# ---------------------------------------------------------------------------

_RUMPELSTILTSKIN_FORCED: list[tuple[str, str]] = [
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

_RUMPELSTILTSKIN_NATURAL: list[tuple[str, str]] = [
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

# Hansel and Gretel — aliases: "Witch" vs "Old Woman"
# Anchors: Hansel, Gretel, Cottage, Forest, Oven
_HANSEL_AND_GRETEL_FORCED: list[tuple[str, str]] = [
    (
        "forced_witch",
        "Witch lured Hansel and Gretel to Cottage in Forest. "
        "Witch trapped Hansel in Cottage. "
        "Witch forced Gretel to work at Oven. "
        "Hansel and Gretel escaped from Cottage into Forest.",
    ),
    (
        "forced_old_woman",
        "Old Woman lured Hansel and Gretel to Cottage in Forest. "
        "Old Woman trapped Hansel in Cottage. "
        "Old Woman forced Gretel to work at Oven. "
        "Hansel and Gretel escaped from Cottage into Forest.",
    ),
]

_HANSEL_AND_GRETEL_NATURAL: list[tuple[str, str]] = [
    (
        "natural_a_witch",
        "A wicked Witch lived in a Cottage deep in the Forest. "
        "The Witch lured Hansel and Gretel inside with sweets. "
        "The Witch locked Hansel in a cage and made Gretel tend the Oven. "
        "Hansel and Gretel outsmarted the Witch and fled into the Forest.",
    ),
    (
        "natural_b_old_woman",
        "An Old Woman lived in a Cottage deep in the Forest. "
        "The Old Woman lured Hansel and Gretel inside with sweets. "
        "The Old Woman locked Hansel in a cage and made Gretel tend the Oven. "
        "Hansel and Gretel outsmarted the Old Woman and fled into the Forest.",
    ),
]

# Cinderella — aliases: "Fairy Godmother" vs "Magical Woman"
# Anchors: Cinderella, Pumpkin, Carriage, Glass Slipper, Ball, Palace, Prince
_CINDERELLA_FORCED: list[tuple[str, str]] = [
    (
        "forced_fairy_godmother",
        "Fairy Godmother transformed Pumpkin into Carriage for Cinderella. "
        "Fairy Godmother gave Glass Slipper to Cinderella. "
        "Fairy Godmother sent Cinderella to Ball at Palace. "
        "Prince danced with Cinderella at Ball.",
    ),
    (
        "forced_magical_woman",
        "Magical Woman transformed Pumpkin into Carriage for Cinderella. "
        "Magical Woman gave Glass Slipper to Cinderella. "
        "Magical Woman sent Cinderella to Ball at Palace. "
        "Prince danced with Cinderella at Ball.",
    ),
]

_CINDERELLA_NATURAL: list[tuple[str, str]] = [
    (
        "natural_a_fairy_godmother",
        "The Fairy Godmother appeared and transformed a Pumpkin into a golden Carriage for Cinderella. "
        "The Fairy Godmother gifted Cinderella a Glass Slipper and sent her to the Ball at the Palace. "
        "The Prince was enchanted and danced with Cinderella at the Ball.",
    ),
    (
        "natural_b_magical_woman",
        "A Magical Woman appeared and transformed a Pumpkin into a golden Carriage for Cinderella. "
        "The Magical Woman gifted Cinderella a Glass Slipper and sent her to the Ball at the Palace. "
        "The Prince was enchanted and danced with Cinderella at the Ball.",
    ),
]

# Wizard of Oz — THREE alias pairs for a larger graph (~20-30 nodes).
#   "Dorothy" vs "Kansas Girl"
#   "Wicked Witch" vs "Evil Sorceress"
#   "Wizard" vs "Great Oz"
# Anchors (identical in both variants): Toto, Kansas, Tornado, Munchkinland,
#   Ruby Slippers, Glinda, Yellow Brick Road, Emerald City, Scarecrow,
#   Tin Woodman, Cowardly Lion, Flying Monkeys, Water, Brain, Heart, Courage
#
# Because each variant swaps ALL THREE alias tokens, the neighbor sets of
# any alias pair will differ on the *other* alias names.  Strict mode should
# miss every pair; relaxed mode (Jaccard ~0.75+) should surface all three.
_WIZARD_OF_OZ_FORCED: list[tuple[str, str]] = [
    (
        "forced_dorothy",
        "Dorothy lived in Kansas with Toto. "
        "Tornado carried Dorothy from Kansas to Munchkinland. "
        "Glinda gave Ruby Slippers to Dorothy in Munchkinland. "
        "Dorothy followed Yellow Brick Road to Emerald City with Scarecrow and Tin Woodman and Cowardly Lion. "
        "Wicked Witch sent Flying Monkeys after Dorothy in Munchkinland. "
        "Wicked Witch threatened Scarecrow and Tin Woodman and Cowardly Lion. "
        "Dorothy defeated Wicked Witch with Water. "
        "Wizard ruled Emerald City. "
        "Dorothy met Wizard in Emerald City. "
        "Scarecrow asked Wizard for Brain in Emerald City. "
        "Tin Woodman asked Wizard for Heart in Emerald City. "
        "Cowardly Lion asked Wizard for Courage in Emerald City. "
        "Dorothy returned to Kansas with Toto and Ruby Slippers.",
    ),
    (
        "forced_kansas_girl",
        "Kansas Girl lived in Kansas with Toto. "
        "Tornado carried Kansas Girl from Kansas to Munchkinland. "
        "Glinda gave Ruby Slippers to Kansas Girl in Munchkinland. "
        "Kansas Girl followed Yellow Brick Road to Emerald City with Scarecrow and Tin Woodman and Cowardly Lion. "
        "Evil Sorceress sent Flying Monkeys after Kansas Girl in Munchkinland. "
        "Evil Sorceress threatened Scarecrow and Tin Woodman and Cowardly Lion. "
        "Kansas Girl defeated Evil Sorceress with Water. "
        "Great Oz ruled Emerald City. "
        "Kansas Girl met Great Oz in Emerald City. "
        "Scarecrow asked Great Oz for Brain in Emerald City. "
        "Tin Woodman asked Great Oz for Heart in Emerald City. "
        "Cowardly Lion asked Great Oz for Courage in Emerald City. "
        "Kansas Girl returned to Kansas with Toto and Ruby Slippers.",
    ),
]

_WIZARD_OF_OZ_NATURAL: list[tuple[str, str]] = [
    (
        "natural_a_dorothy",
        "Dorothy lived a quiet life in Kansas with her dog Toto. "
        "One day a fierce Tornado swept Dorothy from Kansas to the land of Munchkinland. "
        "The kind Glinda presented Dorothy with the magical Ruby Slippers in Munchkinland. "
        "Dorothy journeyed along the Yellow Brick Road toward the Emerald City, "
        "joined by the Scarecrow, the Tin Woodman, and the Cowardly Lion. "
        "The Wicked Witch who ruled Munchkinland sent her Flying Monkeys after Dorothy. "
        "The Wicked Witch also threatened the Scarecrow, the Tin Woodman, and the Cowardly Lion. "
        "Dorothy defeated the Wicked Witch by dousing her with Water. "
        "The great Wizard held court in the Emerald City. "
        "Dorothy sought help from the Wizard, the Scarecrow asked the Wizard for a Brain, "
        "the Tin Woodman begged the Wizard for a Heart, and the Cowardly Lion requested Courage. "
        "At last Dorothy used the Ruby Slippers to return to Kansas with Toto.",
    ),
    (
        "natural_b_kansas_girl",
        "A Kansas Girl lived a quiet life in Kansas with her dog Toto. "
        "One day a fierce Tornado swept the Kansas Girl from Kansas to the land of Munchkinland. "
        "The kind Glinda presented the Kansas Girl with the magical Ruby Slippers in Munchkinland. "
        "The Kansas Girl journeyed along the Yellow Brick Road toward the Emerald City, "
        "joined by the Scarecrow, the Tin Woodman, and the Cowardly Lion. "
        "The Evil Sorceress who ruled Munchkinland sent her Flying Monkeys after the Kansas Girl. "
        "The Evil Sorceress also threatened the Scarecrow, the Tin Woodman, and the Cowardly Lion. "
        "The Kansas Girl defeated the Evil Sorceress by dousing her with Water. "
        "The Great Oz held court in the Emerald City. "
        "The Kansas Girl sought help from the Great Oz, the Scarecrow asked the Great Oz for a Brain, "
        "the Tin Woodman begged the Great Oz for a Heart, and the Cowardly Lion requested Courage. "
        "At last the Kansas Girl used the Ruby Slippers to return to Kansas with Toto.",
    ),
]

STORY_REGISTRY: dict[str, tuple[list[tuple[str, str]], list[tuple[str, str]]]] = {
    "rumpelstiltskin": (_RUMPELSTILTSKIN_FORCED, _RUMPELSTILTSKIN_NATURAL),
    "hansel_and_gretel": (_HANSEL_AND_GRETEL_FORCED, _HANSEL_AND_GRETEL_NATURAL),
    "cinderella": (_CINDERELLA_FORCED, _CINDERELLA_NATURAL),
    "wizard_of_oz": (_WIZARD_OF_OZ_FORCED, _WIZARD_OF_OZ_NATURAL),
}

# ---------------------------------------------------------------------------
# Ground-truth alias pairs per story.
#
# Used to compute entity-resolution precision / recall / F1 by comparing
# the optimizer's merged aliases against these known-correct pairs.
# Each pair is an unordered frozenset of two entity names.
# ---------------------------------------------------------------------------

EXPECTED_ALIAS_PAIRS: dict[str, set[frozenset[str]]] = {
    "rumpelstiltskin": {
        frozenset({"Little Man", "Rumpelstiltskin"}),
    },
    "hansel_and_gretel": {
        frozenset({"Witch", "Old Woman"}),
    },
    "cinderella": {
        frozenset({"Fairy Godmother", "Magical Woman"}),
    },
    "wizard_of_oz": {
        frozenset({"Dorothy", "Kansas Girl"}),
        frozenset({"Wicked Witch", "Evil Sorceress"}),
        frozenset({"Wizard", "Great Oz"}),
    },
}

STORY_FOLDER_MAP: dict[str, str] = {
    "rumpelstiltskin": "rumplestiltskin",
    "hansel_and_gretel": "hansel_gretel",
    "cinderella": "cinderella",
    "wizard_of_oz": "oz",
}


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
    story: str = "rumpelstiltskin",
    jaccard_threshold: float = NEIGHBOR_JACCARD_THRESHOLD,
    min_shared_neighbors: int = MIN_SHARED_NEIGHBORS,
    max_passes: int = 1,
    optimization_result: dict[str, Any] | None = None,
) -> dict[str, Any]:
    removed_nodes = pre["nodes"] - post["nodes"]
    compression_rate = (removed_nodes / pre["nodes"] * 100.0) if pre["nodes"] else 0.0
    merged_aliases = _extract_merged_aliases_from_graph(working_dir)
    expected = EXPECTED_ALIAS_PAIRS.get(story, set())
    er_metrics = _compute_er_metrics(merged_aliases, expected)

    report: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "mode": mode,
        "strategy": strategy,
        "working_dir": working_dir,
        "dataset": story.replace("_", " ").title(),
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
        description="Fable duplicate-node benchmark for graph optimizer."
    )
    parser.add_argument(
        "--story",
        choices=sorted(STORY_REGISTRY),
        default="rumpelstiltskin",
        help="Which fable to benchmark (default: rumpelstiltskin).",
    )
    parser.add_argument(
        "--mode",
        choices=["forced", "natural"],
        default="forced",
        help="forced = templated facts (guaranteed duplicates); "
        "natural = prose fable paragraphs (realistic extraction).",
    )
    parser.add_argument(
        "--strategy",
        choices=["strict", "relaxed"],
        default="strict",
        help="strict = exact neighbor-set match (original); "
        "relaxed = Jaccard similarity threshold.",
    )
    parser.add_argument(
        "--passes",
        type=int,
        default=1,
        help="Max optimization passes (1 = single-pass, >1 = multi-pass "
        "until convergence or cap). Default: 1.",
    )
    args = parser.parse_args()
    story: str = args.story
    mode: str = args.mode
    strategy: str = args.strategy
    max_passes: int = args.passes

    _require_openai_api_key()

    forced_variants, natural_variants = STORY_REGISTRY[story]
    variants = forced_variants if mode == "forced" else natural_variants

    working_dir = WORKING_DIR
    print(
        f"[Benchmark] Story: {story}  Mode: {mode}  "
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
        story=story,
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

    # Archive to benchmarks/<fable_folder>/<single_pass|multi_pass>/
    benchmarks_root = os.path.join(os.path.dirname(working_dir) or ".", "benchmarks")
    fable_folder = STORY_FOLDER_MAP.get(story, story)
    pass_folder = "multi_pass" if max_passes > 1 else "single_pass"
    benchmarks_dir = os.path.join(benchmarks_root, fable_folder, pass_folder)
    os.makedirs(benchmarks_dir, exist_ok=True)

    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    archive_name = f"fable_duplicate_node_metrics_{story}_{strategy}_{ts}.json"
    archive_path = os.path.join(benchmarks_dir, archive_name)
    shutil.copy2(report_path, archive_path)
    print(f"[Benchmark] Archived to: {archive_path}")

    if os.path.exists(pre_graphml_tmp):
        pre_graph_archive = os.path.join(
            benchmarks_dir, f"graph_pre_{story}_{strategy}_{ts}.graphml"
        )
        shutil.copy2(pre_graphml_tmp, pre_graph_archive)
        os.remove(pre_graphml_tmp)
        print(f"[Benchmark] Pre-optimization graph archived to: {pre_graph_archive}")

    if os.path.exists(graphml_src):
        post_graph_archive = os.path.join(
            benchmarks_dir, f"graph_post_{story}_{strategy}_{ts}.graphml"
        )
        shutil.copy2(graphml_src, post_graph_archive)
        print(f"[Benchmark] Post-optimization graph archived to: {post_graph_archive}")


if __name__ == "__main__":
    asyncio.run(main())
