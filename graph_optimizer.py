"""
Self-Healing graph optimizer: deduplicate entities using Structural Equivalence,
embedding cosine similarity, and LLM coreference verification. Compresses the
LightRAG knowledge graph by merging coreferent nodes identified by either channel.
"""

import json
import os
import re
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
NEIGHBOR_JACCARD_THRESHOLD = 0.3
MIN_SHARED_NEIGHBORS = 2

# Embedding similarity channel
EMBEDDING_MODEL = "text-embedding-3-small"
EMBEDDING_SIMILARITY_THRESHOLD = 0.75

# Description-embedding channel: cosine similarity over LightRAG's per-node
# description text. Set equal to the name+neighbor channel threshold (0.75)
# rather than higher, because descriptions cross-reference other un-merged
# alias names which reduces raw cosine similarity despite structural equivalence.
DESCRIPTION_EMBEDDING_THRESHOLD = 0.75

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


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    """Cosine similarity between two equal-length vectors."""
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = sum(x * x for x in a) ** 0.5
    norm_b = sum(x * x for x in b) ** 0.5
    denom = norm_a * norm_b
    return dot / denom if denom else 0.0


def find_embedding_similar_pairs(
    G: nx.Graph,
    client: OpenAI,
    *,
    threshold: float = EMBEDDING_SIMILARITY_THRESHOLD,
    model: str = EMBEDDING_MODEL,
) -> list[tuple[str, str]]:
    """
    Find candidate duplicate-node pairs by embedding cosine similarity of node
    names + entity types.

    This channel catches duplicates that share no clean structural neighbors —
    the interdependent-cluster failure mode of pure structural equivalence.
    Descriptions are intentionally excluded from the embedded text because they
    may cross-reference other duplicate nodes, poisoning the similarity signal.

    Returns:
        List of (node_a, node_b) sorted lexicographically per pair.
    """
    nodes = list(G.nodes())
    if len(nodes) < 2:
        return []

    texts = []
    for n in nodes:
        entity_type = (G.nodes[n].get("entity_type") or "").strip()
        neighbors = sorted(str(nb) for nb in G.neighbors(n))[:10]
        text = f"{n} ({entity_type})" if entity_type else str(n)
        if neighbors:
            text += ": " + ", ".join(neighbors)
        texts.append(text)

    resp = client.embeddings.create(input=texts, model=model)
    vecs = [e.embedding for e in resp.data]

    pairs: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for i in range(len(nodes)):
        for j in range(i + 1, len(nodes)):
            a, b = str(nodes[i]), str(nodes[j])
            if G.has_edge(a, b):
                continue
            key = (a, b) if a < b else (b, a)
            if key in seen:
                continue
            if _cosine_similarity(vecs[i], vecs[j]) >= threshold:
                seen.add(key)
                pairs.append(key)
    return pairs


def _mask_entity_names(text: str, names: list[str], placeholder: str = "[ENTITY]") -> str:
    """
    Replace every occurrence of any name in *names* with *placeholder*.

    Names are matched case-insensitively at word boundaries.  Longer names are
    substituted first so that multi-word entities (e.g.  ``Byte League Grand
    Final``) are masked as a unit rather than leaving a residual ``Grand
    Final`` token after a shorter ``Byte League`` substitution.
    """
    if not text or not names:
        return text
    masked = text
    for name in sorted({n for n in names if n}, key=len, reverse=True):
        try:
            pattern = r"\b" + re.escape(name) + r"\b"
            masked = re.sub(pattern, placeholder, masked, flags=re.IGNORECASE)
        except re.error:
            continue
    return masked


def find_description_similar_pairs(
    G: nx.Graph,
    client: OpenAI,
    *,
    threshold: float = DESCRIPTION_EMBEDDING_THRESHOLD,
    model: str = EMBEDDING_MODEL,
) -> list[tuple[str, str]]:
    """
    Find candidate duplicate-node pairs by cosine similarity of their
    LightRAG-extracted ``description`` fields.

    This channel directly attacks the structural-candidacy-failure mode in
    which an alias pair has near-zero shared neighbors because LightRAG
    extracted asymmetric relations for the primary name and the alias form.
    The description text typically paraphrases the same fact across both
    names, providing a high-signal semantic anchor that the structural and
    name+neighbor channels miss.

    Before embedding, every entity name in the graph (including the node's
    own name) is masked with the placeholder ``[ENTITY]``.  This prevents
    cross-alias contamination: e.g. for the ``ZeroX`` / ``The Pro Gamer``
    alias pair, the original descriptions reference *different* un-merged
    aliases (``Phantom Squad`` vs ``The Esports Organisation``) which pulls
    raw cosine similarity down despite structural equivalence.  Masking
    reduces both descriptions to their semantic skeleton, surfacing the
    paraphrase relationship the verifier then confirms.

    Nodes with empty description fields are excluded.  The LLM verifier
    still gates every merge, so precision is preserved.

    Returns:
        List of (node_a, node_b) sorted lexicographically per pair.
    """
    nodes = [n for n in G.nodes() if (G.nodes[n].get("description") or "").strip()]
    if len(nodes) < 2:
        return []

    all_names = [str(n) for n in G.nodes()]
    texts = [
        _mask_entity_names(
            (G.nodes[n].get("description") or "").strip()[:1000],
            all_names,
        )
        for n in nodes
    ]

    resp = client.embeddings.create(input=texts, model=model)
    vecs = [e.embedding for e in resp.data]

    pairs: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for i in range(len(nodes)):
        for j in range(i + 1, len(nodes)):
            a, b = str(nodes[i]), str(nodes[j])
            if G.has_edge(a, b):
                continue
            key = (a, b) if a < b else (b, a)
            if key in seen:
                continue
            if _cosine_similarity(vecs[i], vecs[j]) >= threshold:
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


def verify_semantic_equivalence(
    node_a: str,
    node_b: str,
    context: str = "",
    *,
    client: OpenAI | None = None,
) -> dict[str, Any]:
    """
    Use the LLM to decide if two entity names refer to the same real-world concept.

    Args:
        node_a: First entity name.
        node_b: Second entity name.
        context: Optional extra context (e.g., neighbor names or relation types).
        client: Optional pre-built OpenAI client; a new one is created if omitted.

    Returns:
        Dict with keys "identical" (bool) and "reason" (str).
    """
    if client is None:
        client = OpenAI(
            api_key=_require_openai_api_key(),
            base_url=os.getenv("OPENAI_BASE_URL") or "https://api.openai.com/v1",
        )
    system_prompt = (
        "You are a Knowledge Graph entity resolution bot performing coreference resolution. "
        "You will be given two entity nodes from a knowledge graph that share overlapping "
        "structural relationships. Your task is to determine whether they refer to the SAME "
        "individual entity instance — not whether they are the same concept type. "
        "Two nodes are coreferent if they describe the same real-world person, place, "
        "organization, or object, even if named differently (e.g., a person's full name vs "
        "their role title, a location's formal name vs a nickname, an object's scientific name "
        "vs a colloquial one). "
        "Entity types are extracted automatically and may be inconsistent across documents for "
        "the same real-world entity — for example, a research station may be tagged as 'geo' "
        "in one document and 'organization' in another. Treat entity types as weak hints, not "
        "hard constraints. Weight shared neighbors and the plausibility of coreference heavily. "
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
    embedding_threshold: float = EMBEDDING_SIMILARITY_THRESHOLD,
    description_threshold: float = DESCRIPTION_EMBEDDING_THRESHOLD,
    max_passes: int = 1,
) -> dict[str, Any]:
    """
    Self-healing pipeline: load graph -> find candidate pairs (structural +
    name-embedding + description-embedding channels) -> verify with LLM ->
    merge confirmed pairs -> save.  Repeats up to *max_passes* times until
    convergence (zero merges) or the pass cap is reached.

    Args:
        strategy: ``"strict"`` (exact neighbor-set match) or ``"relaxed"``
            (Jaccard similarity with guardrails).
        jaccard_threshold: Minimum Jaccard index for relaxed mode.
        min_shared_neighbors: Minimum shared-neighbor count for relaxed mode.
        embedding_threshold: Minimum cosine similarity for the name+neighbor
            embedding channel.  Set to 1.0 to disable this channel.
        description_threshold: Minimum cosine similarity for the description
            embedding channel.  Set to 1.0 to disable this channel.
        max_passes: Maximum optimization passes.  ``1`` preserves original
            single-pass behaviour.

    Returns:
        Dict with keys ``total_passes_run``, ``converged``, ``per_pass``
        (list of per-pass snapshots), and overall summary fields.  Each
        per-pass entry includes a ``merged_pairs_with_channel`` list of
        ``[keep, remove, [channel, ...]]`` triples, where channel is one of
        ``"structural"``, ``"embedding"``, ``"description"``.
    """
    if working_dir is None:
        working_dir = WORKING_DIR

    print(
        f"[Graph Optimizer] Strategy: {strategy}  max_passes: {max_passes}  "
        f"embedding_threshold: {embedding_threshold}  "
        f"description_threshold: {description_threshold}"
    )
    print("[Graph Optimizer] Loading graph...")
    client = OpenAI(
        api_key=_require_openai_api_key(),
        base_url=os.getenv("OPENAI_BASE_URL") or "https://api.openai.com/v1",
    )
    current = load_graph(working_dir)
    initial_nodes = current.number_of_nodes()
    initial_edges = current.number_of_edges()

    empty_result: dict[str, Any] = {
        "strategy": strategy,
        "jaccard_threshold": jaccard_threshold,
        "min_shared_neighbors": min_shared_neighbors,
        "embedding_threshold": embedding_threshold,
        "description_threshold": description_threshold,
        "max_passes": max_passes,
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

        structural_pairs = find_structurally_equivalent_pairs(
            current,
            strategy=strategy,
            jaccard_threshold=jaccard_threshold,
            min_shared_neighbors=min_shared_neighbors,
        )
        try:
            embedding_pairs = find_embedding_similar_pairs(
                current, client, threshold=embedding_threshold
            )
        except Exception as e:
            print(f"[Graph Optimizer] Embedding channel failed: {e}. Skipping.")
            embedding_pairs = []
        try:
            description_pairs = find_description_similar_pairs(
                current, client, threshold=description_threshold
            )
        except Exception as e:
            print(f"[Graph Optimizer] Description channel failed: {e}. Skipping.")
            description_pairs = []

        # Track per-channel attribution: which channel(s) surfaced each pair
        channel_attribution: dict[tuple[str, str], list[str]] = {}
        for chan_name, plist in (
            ("structural", structural_pairs),
            ("embedding", embedding_pairs),
            ("description", description_pairs),
        ):
            for p in plist:
                key = (p[0], p[1]) if p[0] < p[1] else (p[1], p[0])
                channel_attribution.setdefault(key, []).append(chan_name)

        # Union of candidates; preserve insertion order with structural first
        seen_pairs: set[tuple[str, str]] = set()
        pairs: list[tuple[str, str]] = []
        for p in structural_pairs + embedding_pairs + description_pairs:
            key = (p[0], p[1]) if p[0] < p[1] else (p[1], p[0])
            if key not in seen_pairs:
                seen_pairs.add(key)
                pairs.append(key)

        print(
            f"[Graph Optimizer] Pass {pass_num}/{max_passes}: "
            f"{len(pairs)} candidate pair(s) "
            f"(structural={len(structural_pairs)}, embedding={len(embedding_pairs)}, "
            f"description={len(description_pairs)})."
        )

        if not pairs:
            per_pass_results.append({
                "pass": pass_num,
                "nodes_before": pass_nodes_before,
                "nodes_after": pass_nodes_before,
                "edges_before": pass_edges_before,
                "edges_after": pass_edges_before,
                "num_candidate_pairs": 0,
                "num_candidate_pairs_structural": len(structural_pairs),
                "num_candidate_pairs_embedding": len(embedding_pairs),
                "num_candidate_pairs_description": len(description_pairs),
                "num_merges": 0,
                "merged_pairs": [],
                "merged_pairs_with_channel": [],
            })
            converged = True
            print(f"[Graph Optimizer] Pass {pass_num}: no candidates. Converged.")
            break

        def _context_for(a: str, b: str) -> str:
            neighbors = set(current.neighbors(a)) | set(current.neighbors(b))
            type_a = (current.nodes[a].get("entity_type") or "").strip()
            type_b = (current.nodes[b].get("entity_type") or "").strip()
            desc_a = (current.nodes[a].get("description") or "").strip()
            desc_b = (current.nodes[b].get("description") or "").strip()
            ctx = "Neighbors: " + ", ".join(sorted(neighbors)[:15])
            if type_a:
                ctx += f"\nEntity type of {a}: {type_a}"
            if type_b:
                ctx += f"\nEntity type of {b}: {type_b}"
            if desc_a:
                ctx += f"\nExtracted description of {a}: {desc_a[:300]}"
            if desc_b:
                ctx += f"\nExtracted description of {b}: {desc_b[:300]}"
            return ctx

        pass_merged: list[tuple[str, str]] = []
        pass_merged_with_channel: list[tuple[str, str, list[str]]] = []
        for a, b in pairs:
            if not current.has_node(a) or not current.has_node(b):
                continue
            context = _context_for(a, b)
            try:
                result = verify_semantic_equivalence(a, b, context, client=client)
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
            pair_key = (a, b) if a < b else (b, a)
            channels = channel_attribution.get(pair_key, [])
            print(
                f"[Graph Optimizer] Pass {pass_num}: merging {remove!r} -> {keep!r}  "
                f"(channels: {','.join(channels) or 'unknown'}; "
                f"reason: {result.get('reason', '')[:60]}...)"
            )
            current = merge_nodes_and_save(current, keep, remove, working_dir)
            pass_merged.append((keep, remove))
            pass_merged_with_channel.append((keep, remove, list(channels)))

        pass_nodes_after = current.number_of_nodes()
        pass_edges_after = current.number_of_edges()

        per_pass_results.append({
            "pass": pass_num,
            "nodes_before": pass_nodes_before,
            "nodes_after": pass_nodes_after,
            "edges_before": pass_edges_before,
            "edges_after": pass_edges_after,
            "num_candidate_pairs": len(pairs),
            "num_candidate_pairs_structural": len(structural_pairs),
            "num_candidate_pairs_embedding": len(embedding_pairs),
            "num_candidate_pairs_description": len(description_pairs),
            "num_merges": len(pass_merged),
            "merged_pairs": list(pass_merged),
            "merged_pairs_with_channel": [
                [k, r, c] for (k, r, c) in pass_merged_with_channel
            ],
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
        "strategy": strategy,
        "jaccard_threshold": jaccard_threshold,
        "min_shared_neighbors": min_shared_neighbors,
        "embedding_threshold": embedding_threshold,
        "description_threshold": description_threshold,
        "max_passes": max_passes,
        "total_passes_run": total_passes,
        "converged": converged,
        "per_pass": per_pass_results,
        "initial_nodes": initial_nodes,
        "initial_edges": initial_edges,
        "final_nodes": final_nodes,
        "final_edges": final_edges,
    }
