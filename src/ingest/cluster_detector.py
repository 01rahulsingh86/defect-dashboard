"""
Recurrence Cluster Detector
Detects when a new bug is semantically identical to an existing one.
Groups them into clusters so support teams see the full recurrence history.
"""
import math
import logging
from typing import Optional

log = logging.getLogger(__name__)
CLUSTER_THRESHOLD = 0.90


def cosine_similarity(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a)) or 1.0
    norm_b = math.sqrt(sum(x * x for x in b)) or 1.0
    return dot / (norm_a * norm_b)


def find_recurrence_cluster(new_vector: list[float], existing_vectors: list[dict], threshold: float = CLUSTER_THRESHOLD) -> Optional[str]:
    """
    Returns cluster_id if new_vector is similar to an existing bug.
    Creates new cluster_id anchored on the matching bug's key if none exists.
    """
    best_match = None
    best_score = 0.0
    for item in existing_vectors:
        score = cosine_similarity(new_vector, item["vector"])
        if score > threshold and score > best_score:
            best_score = score
            best_match = item
    if best_match is None:
        return None
    meta = best_match.get("metadata", {})
    existing_cluster = meta.get("cluster_id")
    if existing_cluster:
        return existing_cluster
    anchor_key = best_match["id"]
    cluster_id = f"cluster_{anchor_key}"
    log.info(f"New cluster '{cluster_id}' (similarity: {best_score:.3f})")
    return cluster_id


def get_cluster_members(cluster_id: str, all_metadata: list[dict]) -> list[dict]:
    members = [m for m in all_metadata if m.get("cluster_id") == cluster_id]
    return sorted(members, key=lambda m: m.get("created", ""))


def format_recurrence_context(members: list[dict]) -> str:
    if not members:
        return ""
    lines = [f"RECURRENCE HISTORY: This issue appeared {len(members)} time(s):"]
    for i, m in enumerate(members, 1):
        fix = ", ".join(m.get("fix_versions", [])) or "unknown release"
        lines.append(f"  [{i}] {m['key']} ({(m.get('created',''))[:10]}, fixed in {fix}): {(m.get('rca',''))[:120]}")
    return "\n".join(lines)
