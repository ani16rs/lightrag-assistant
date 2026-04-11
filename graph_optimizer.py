"""
Self-Healing graph optimizer: deduplicate entities using Structural Equivalence
and LLM verification. Compresses the LightRAG knowledge graph by merging
semantically identical nodes that share the same structural neighborhood.
"""

import json
import os
from typing import Any

import networkx as nx
from networkx.algorithms.minors import contracted_nodes
from openai import OpenAI

from configs import LLM_MODEL, WORKING_DIR
from utils import _require_openai_api_key


GRAPH_FILENAME = "graph_chunk_entity_relation.graphml"

# Edge attribute used as "relationship type" for structural equivalence (LightRAG uses "keywords")
EDGE_RELATION_KEY = "keywords"

# Relaxed matching defaults
NEIGHBOR_JACCARD_THRESHOLD = 0.5
MIN_SHARED_NEIGHBORS = 2


def _jaccard_similarity(a: frozenset[str], b: frozenset[str]) -> float:
    """Jaccard index of two sets.  Returns 0.0 when the union is empty."""
    union = a | b
    if not union:
        return 0.0
    return len(a & b) / len(union)


def load_graph(working_dir: str = "./rag_storage") -> nx.Graph:
    """
    Load the LightRAG knowledge graph from GraphML.

    Args:
        working_dir: Directory containing graph_chunk_entity_relation.graphml.

    Returns:
        NetworkX graph. Returns an empty Graph if the file does not exist.
    """
    path = os.path.join(working_dir, GRAPH_FILENAME)
    if not os.path.exists(path):
        return nx.Graph()
    return nx.read_graphml(path)


def _node_neighborhood_signature(G: nx.Graph, node: str) -> frozenset[str]:
    """
    Build a canonical signature of a node's neighborhood: the set of
    neighbor names.  Two nodes with the same neighbor set are structurally
    equivalent candidates for semantic verification.

    Edge keywords are intentionally excluded because LLM extraction produces
    slightly different keyword strings for semantically identical relations,
    making exact-match on keywords too strict to ever find real duplicates.
    """
    return frozenset(str(n) for n in G.neighbors(node))


def find_structurally_equivalent_pairs(
    G: nx.Graph,
    *,
    strategy: str = "strict",
    jaccard_threshold: float = NEIGHBOR_JACCARD_THRESHOLD,
    min_shared_neighbors: int = MIN_SHARED_NEIGHBORS,
) -> list[tuple[str, str]]:
    """
    Find candidate duplicate-node pairs based on neighborhood overlap.

    Strategies:
        strict  - Exact neighbor-set equality (original behaviour).
        relaxed - Jaccard similarity >= *jaccard_threshold* with at least
                  *min_shared_neighbors* common neighbors.

    Returns:
        List of (node_a, node_b) sorted lexicographically per pair.
    """
    if G.number_of_nodes() == 0:
        return []

    nodes = list(G.nodes())
    signatures: dict[str, frozenset[str]] = {}
    for n in nodes:
        signatures[str(n)] = _node_neighborhood_signature(G, str(n))

    pairs: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for i in range(len(nodes)):
        for j in range(i + 1, len(nodes)):
            a, b = str(nodes[i]), str(nodes[j])
            if a == b:
                continue
            key = (a, b) if a < b else (b, a)
            if key in seen:
                continue

            sig_a, sig_b = signatures[a], signatures[b]

            if strategy == "relaxed":
                if not sig_a or not sig_b:
                    continue
                if len(sig_a & sig_b) < min_shared_neighbors:
                    continue
                if _jaccard_similarity(sig_a, sig_b) < jaccard_threshold:
                    continue
            else:
                if sig_a != sig_b:
                    continue

            if G.has_edge(a, b):
                continue
            seen.add(key)
            pairs.append(key)
    return pairs


def _coerce_json_object(text: str) -> dict[str, Any]:
    """Parse LLM output into a JSON object; strip markdown code fences if present."""
    payload = text.strip()
    if payload.startswith("```"):
        lines = payload.splitlines()
        if lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].startswith("```"):
            lines = lines[:-1]
        payload = "\n".join(lines)
    data = json.loads(payload)
    if not isinstance(data, dict):
        raise ValueError("Model output was not a JSON object.")
    return data


def verify_semantic_equivalence(node_a: str, node_b: str, context: str = "") -> dict[str, Any]:
    """
    Use the LLM to decide if two entity names refer to the same real-world concept.

    Args:
        node_a: First entity name.
        node_b: Second entity name.
        context: Optional extra context (e.g., neighbor names or relation types).

    Returns:
        Dict with keys "identical" (bool) and "reason" (str).
    """
    client = OpenAI(
        api_key=_require_openai_api_key(),
        base_url=os.getenv("OPENAI_BASE_URL") or "https://api.openai.com/v1",
    )
    system_prompt = (
        "You are a Knowledge Graph entity resolution bot. You will be given two entity names "
        "that share the exact same structural relationships in a graph. Determine if they are "
        "semantically identical (referring to the exact same real-world concept, e.g., 'Apples' "
        "and 'Apple', or 'March 15' and 'March 15th'). "
        'Reply with ONLY a JSON object: {"identical": true/false, "reason": "brief explanation"}.'
    )
    user_content = f"Entity A: {node_a}\nEntity B: {node_b}"
    if context.strip():
        user_content += f"\nContext (e.g. shared neighbors/relations): {context.strip()}"
    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ],
        response_format={"type": "json_object"},
    )
    content = (response.choices[0].message.content or "").strip()
    parsed = _coerce_json_object(content)
    identical = parsed.get("identical", False)
    if not isinstance(identical, bool):
        identical = str(identical).lower() in ("true", "1", "yes")
    return {"identical": identical, "reason": parsed.get("reason", "") or ""}


def merge_nodes_and_save(
    G: nx.Graph,
    node_to_keep: str,
    node_to_remove: str,
    working_dir: str = "./rag_storage",
) -> nx.Graph:
    """
    Merge node_to_remove into node_to_keep via contraction, add the removed
    node's name as an alias on the supernode, and save the graph to GraphML.

    Args:
        G: Current graph (will not be modified; contraction returns a new graph).
        node_to_keep: Node that will remain.
        node_to_remove: Node to merge into node_to_keep.
        working_dir: Directory to write graph_chunk_entity_relation.graphml.

    Returns:
        The new graph after contraction (caller should use this for further steps).
    """
    # Contract: merge node_to_remove into node_to_keep; no self-loops, no contraction metadata
    H = contracted_nodes(
        G,
        node_to_keep,
        node_to_remove,
        self_loops=False,
        copy=True,
        store_contraction_as=None,
    )
    # Add alias on the supernode (node_to_keep)
    existing = H.nodes.get(node_to_keep) or {}
    aliases_str = existing.get("aliases", "")
    if isinstance(aliases_str, list):
        aliases_list = list(aliases_str)
    else:
        aliases_list = [s.strip() for s in str(aliases_str).split(";") if s.strip()]
    if node_to_remove not in aliases_list:
        aliases_list.append(node_to_remove)
    H.nodes[node_to_keep]["aliases"] = ";".join(aliases_list)

    path = os.path.join(working_dir, GRAPH_FILENAME)
    nx.write_graphml(H, path)
    return H


def run_optimization(
    working_dir: str | None = None,
    *,
    strategy: str = "strict",
    jaccard_threshold: float = NEIGHBOR_JACCARD_THRESHOLD,
    min_shared_neighbors: int = MIN_SHARED_NEIGHBORS,
    max_passes: int = 1,
) -> dict[str, Any]:
    """
    Self-healing pipeline: load graph -> find candidate pairs -> verify with
    LLM -> merge confirmed pairs -> save.  Repeats up to *max_passes* times,
    recomputing candidates on the updated graph each pass, until convergence
    (zero merges) or the pass cap is reached.

    Args:
        strategy: ``"strict"`` (exact neighbor-set match) or ``"relaxed"``
            (Jaccard similarity with guardrails).
        jaccard_threshold: Minimum Jaccard index for relaxed mode.
        min_shared_neighbors: Minimum shared-neighbor count for relaxed mode.
        max_passes: Maximum optimization passes.  ``1`` preserves original
            single-pass behaviour.

    Returns:
        Dict with keys ``total_passes_run``, ``converged``, ``per_pass``
        (list of per-pass snapshots), and overall summary fields.
    """
    if working_dir is None:
        working_dir = WORKING_DIR

    print(f"[Graph Optimizer] Strategy: {strategy}  max_passes: {max_passes}")
    print("[Graph Optimizer] Loading graph...")
    current = load_graph(working_dir)
    initial_nodes = current.number_of_nodes()
    initial_edges = current.number_of_edges()

    empty_result: dict[str, Any] = {
        "total_passes_run": 0,
        "converged": True,
        "per_pass": [],
        "initial_nodes": initial_nodes,
        "initial_edges": initial_edges,
        "final_nodes": initial_nodes,
        "final_edges": initial_edges,
    }

    if initial_nodes == 0:
        print("[Graph Optimizer] Graph is empty. Nothing to optimize.")
        return empty_result

    print(f"[Graph Optimizer] Loaded: {initial_nodes} nodes, {initial_edges} edges.")

    per_pass_results: list[dict[str, Any]] = []
    converged = False

    for pass_num in range(1, max_passes + 1):
        pass_nodes_before = current.number_of_nodes()
        pass_edges_before = current.number_of_edges()

        pairs = find_structurally_equivalent_pairs(
            current,
            strategy=strategy,
            jaccard_threshold=jaccard_threshold,
            min_shared_neighbors=min_shared_neighbors,
        )
        print(
            f"[Graph Optimizer] Pass {pass_num}/{max_passes}: "
            f"{len(pairs)} candidate pair(s) ({strategy})."
        )

        if not pairs:
            per_pass_results.append({
                "pass": pass_num,
                "nodes_before": pass_nodes_before,
                "nodes_after": pass_nodes_before,
                "edges_before": pass_edges_before,
                "edges_after": pass_edges_before,
                "num_candidate_pairs": 0,
                "num_merges": 0,
                "merged_pairs": [],
            })
            converged = True
            print(f"[Graph Optimizer] Pass {pass_num}: no candidates. Converged.")
            break

        def _context_for(a: str, b: str) -> str:
            neighbors = set(current.neighbors(a)) | set(current.neighbors(b))
            return "Neighbors: " + ", ".join(sorted(neighbors)[:15])

        pass_merged: list[tuple[str, str]] = []
        for a, b in pairs:
            if not current.has_node(a) or not current.has_node(b):
                continue
            context = _context_for(a, b)
            try:
                result = verify_semantic_equivalence(a, b, context)
            except Exception as e:
                print(f"[Graph Optimizer] LLM verification failed for ({a!r}, {b!r}): {e}")
                continue
            if not result.get("identical", False):
                print(
                    f"[Graph Optimizer] Skipped ({a!r}, {b!r}): "
                    f"not identical — {result.get('reason', 'no reason')[:80]}"
                )
                continue
            keep, remove = (a, b) if len(a) <= len(b) else (b, a)
            if not current.has_node(keep) or not current.has_node(remove):
                continue
            print(
                f"[Graph Optimizer] Pass {pass_num}: merging {remove!r} -> {keep!r}  "
                f"(reason: {result.get('reason', '')[:60]}...)"
            )
            current = merge_nodes_and_save(current, keep, remove, working_dir)
            pass_merged.append((keep, remove))

        pass_nodes_after = current.number_of_nodes()
        pass_edges_after = current.number_of_edges()

        per_pass_results.append({
            "pass": pass_num,
            "nodes_before": pass_nodes_before,
            "nodes_after": pass_nodes_after,
            "edges_before": pass_edges_before,
            "edges_after": pass_edges_after,
            "num_candidate_pairs": len(pairs),
            "num_merges": len(pass_merged),
            "merged_pairs": list(pass_merged),
        })

        if not pass_merged:
            converged = True
            print(f"[Graph Optimizer] Pass {pass_num}: no merges accepted. Converged.")
            break

    final_nodes = current.number_of_nodes()
    final_edges = current.number_of_edges()
    total_passes = len(per_pass_results)
    removed_count = initial_nodes - final_nodes
    rate = (removed_count / initial_nodes * 100) if initial_nodes > 0 else 0.0

    print("[Graph Optimizer] ---- Summary ----")
    print(f"  Passes run: {total_passes}  (converged: {converged})")
    print(f"  Nodes: {initial_nodes} -> {final_nodes}  (removed {removed_count})")
    print(f"  Edges: {initial_edges} -> {final_edges}")
    print(f"  Compression rate (nodes): {rate:.1f}%")
    for pr in per_pass_results:
        print(f"  Pass {pr['pass']}: {pr['num_merges']} merge(s)")
        for keep, remove in pr["merged_pairs"]:
            print(f"    - {remove!r} merged into {keep!r}")
    print("[Graph Optimizer] Done.")

    return {
        "total_passes_run": total_passes,
        "converged": converged,
        "per_pass": per_pass_results,
        "initial_nodes": initial_nodes,
        "initial_edges": initial_edges,
        "final_nodes": final_nodes,
        "final_edges": final_edges,
    }
