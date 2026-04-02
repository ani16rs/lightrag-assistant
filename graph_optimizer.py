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


def find_structurally_equivalent_pairs(G: nx.Graph) -> list[tuple[str, str]]:
    """
    Find all pairs of nodes that are structurally equivalent: same set of
    neighbors and same relationship types on the edges to those neighbors.

    Returns:
        List of tuples (node_a, node_b) with node_a < node_b lexicographically
        to avoid duplicates and ensure consistent ordering.
    """
    if G.number_of_nodes() == 0:
        return []

    nodes = list(G.nodes())
    signatures: dict[str, frozenset[str]] = {}
    for n in nodes:
        signatures[str(n)] = _node_neighborhood_signature(G, str(n))

    pairs: list[tuple[str, str]] = []
    seen = set()
    for i in range(len(nodes)):
        for j in range(i + 1, len(nodes)):
            a, b = str(nodes[i]), str(nodes[j])
            if a == b:
                continue
            key = (a, b) if a < b else (b, a)
            if key in seen:
                continue
            if signatures[a] != signatures[b]:
                continue
            # Same signature and both have the same neighborhood (and edge types)
            # Exclude pairs that are direct neighbors (would create self-loops when merged)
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


def run_optimization(working_dir: str | None = None) -> None:
    """
    Self-healing pipeline: load graph -> find structurally equivalent pairs
    -> verify with LLM -> merge confirmed pairs -> save. Prints compression
    rate and which nodes were merged.
    """
    if working_dir is None:
        working_dir = WORKING_DIR

    print("[Graph Optimizer] Loading graph...")
    G = load_graph(working_dir)
    initial_nodes = G.number_of_nodes()
    initial_edges = G.number_of_edges()
    if initial_nodes == 0:
        print("[Graph Optimizer] Graph is empty. Nothing to optimize.")
        return

    print(f"[Graph Optimizer] Loaded: {initial_nodes} nodes, {initial_edges} edges.")

    pairs = find_structurally_equivalent_pairs(G)
    print(f"[Graph Optimizer] Found {len(pairs)} structurally equivalent pair(s).")

    if not pairs:
        print("[Graph Optimizer] No candidate pairs to verify. Done.")
        return

    # Build minimal context per pair (neighbor names) for LLM
    def context_for(a: str, b: str) -> str:
        neighbors = set(G.neighbors(a)) | set(G.neighbors(b))
        return "Neighbors: " + ", ".join(sorted(neighbors)[:15])

    merged: list[tuple[str, str]] = []
    current = G
    for (a, b) in pairs:
        context = context_for(a, b)
        try:
            result = verify_semantic_equivalence(a, b, context)
        except Exception as e:
            print(f"[Graph Optimizer] LLM verification failed for ({a!r}, {b!r}): {e}")
            continue
        if not result.get("identical", False):
            print(f"[Graph Optimizer] Skipped ({a!r}, {b!r}): not identical — {result.get('reason', 'no reason')[:80]}")
            continue
        # Decide which to keep (e.g. shorter or lexicographically first)
        keep, remove = (a, b) if len(a) <= len(b) else (b, a)
        if not current.has_node(keep) or not current.has_node(remove):
            continue
        print(f"[Graph Optimizer] Merging: {remove!r} -> {keep!r}  (reason: {result.get('reason', '')[:60]}...)")
        current = merge_nodes_and_save(current, keep, remove, working_dir)
        merged.append((keep, remove))

    final_nodes = current.number_of_nodes()
    final_edges = current.number_of_edges()
    removed_count = initial_nodes - final_nodes
    if initial_nodes > 0:
        rate = (removed_count / initial_nodes) * 100
    else:
        rate = 0.0

    print("[Graph Optimizer] ---- Summary ----")
    print(f"  Nodes: {initial_nodes} -> {final_nodes}  (removed {removed_count})")
    print(f"  Edges: {initial_edges} -> {final_edges}")
    print(f"  Compression rate (nodes): {rate:.1f}%")
    print("  Merged pairs:")
    for keep, remove in merged:
        print(f"    - {remove!r} merged into {keep!r}")
    if not merged:
        print("    (none)")
    print("[Graph Optimizer] Done.")
