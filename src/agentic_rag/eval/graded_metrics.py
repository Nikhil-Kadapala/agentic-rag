"""Graded relevance metrics for multi-valid retrieval evaluation.

Grades live on gold labels (0–3). Unlisted retrieved sources score as 0.
Metrics assume a ranked list of sources; callers should pass unique files in
rank order (first occurrence wins) so repeated chunks from one file do not
inflate scores.
"""

from __future__ import annotations

import math
from typing import Mapping


def unique_preserving_order(items: list[str]) -> list[str]:
    """Deduplicate while keeping first-seen rank order."""
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def grades_for_ranking(
    retrieved: list[str],
    grade_map: Mapping[str, int],
    *,
    dedup: bool = True,
) -> list[int]:
    """Map a ranked retrieval list to per-rank relevance grades."""
    ranking = unique_preserving_order(retrieved) if dedup else list(retrieved)
    return [int(grade_map.get(src, 0)) for src in ranking]


def answerable_at_k(
    grades: list[int],
    *,
    k: int = 5,
    threshold: int = 2,
) -> bool:
    """True if any of the top-k grades meets the answerability threshold."""
    window = grades[:k]
    return any(g >= threshold for g in window)


def dcg_at_k(grades: list[int], *, k: int = 5) -> float:
    """Discounted cumulative gain with gain = 2^grade - 1."""
    total = 0.0
    for i, grade in enumerate(grades[:k], start=1):
        gain = (2 ** max(grade, 0)) - 1
        total += gain / math.log2(i + 1)
    return total


def ideal_grades(grade_map: Mapping[str, int], *, k: int = 5) -> list[int]:
    """Best possible top-k grade sequence from the labeled sources."""
    positive = sorted((g for g in grade_map.values() if g > 0), reverse=True)
    return positive[:k]


def ndcg_at_k(
    grades: list[int],
    grade_map: Mapping[str, int],
    *,
    k: int = 5,
) -> float:
    """nDCG@k against the ideal ordering of labeled grades."""
    actual = dcg_at_k(grades, k=k)
    ideal = dcg_at_k(ideal_grades(grade_map, k=k), k=k)
    if ideal <= 0.0:
        return 0.0
    return actual / ideal


def average_precision(
    grades: list[int],
    *,
    k: int = 5,
    relevant_threshold: int = 2,
) -> float:
    """Average precision treating grade >= threshold as relevant."""
    hits = 0
    sum_precisions = 0.0
    for i, grade in enumerate(grades[:k], start=1):
        if grade >= relevant_threshold:
            hits += 1
            sum_precisions += hits / i
    # Denominator: number of labeled relevant docs, capped by k (standard AP@k)
    # Using hits-only when no label count is supplied is wrong; callers should
    # pass labeled_relevant_count via average_precision_labeled.
    return sum_precisions / hits if hits else 0.0


def average_precision_labeled(
    grades: list[int],
    grade_map: Mapping[str, int],
    *,
    k: int = 5,
    relevant_threshold: int = 2,
) -> float:
    """AP@k with denominator = min(k, # labeled relevant sources)."""
    n_relevant = sum(1 for g in grade_map.values() if g >= relevant_threshold)
    if n_relevant == 0:
        return 0.0
    hits = 0
    sum_precisions = 0.0
    for i, grade in enumerate(grades[:k], start=1):
        if grade >= relevant_threshold:
            hits += 1
            sum_precisions += hits / i
    denom = min(k, n_relevant)
    return sum_precisions / denom


def mean_grade_at_k(grades: list[int], *, k: int = 5) -> float:
    """Debug diagnostic: mean grade in top-k (not a claim metric)."""
    window = grades[:k]
    if not window:
        return 0.0
    return sum(window) / len(window)


def score_ranking(
    retrieved: list[str],
    grade_map: Mapping[str, int],
    *,
    k: int = 5,
    answerable_threshold: int = 2,
) -> dict[str, float | bool | list[int]]:
    """Compute the full graded metric bundle for one query ranking."""
    ranking = unique_preserving_order(retrieved)
    grades = grades_for_ranking(ranking, grade_map, dedup=False)
    return {
        "unique_retrieved": ranking[:k],
        "grades_at_k": grades[:k],
        "answerable_at_k": answerable_at_k(
            grades, k=k, threshold=answerable_threshold
        ),
        "ndcg_at_k": ndcg_at_k(grades, grade_map, k=k),
        "map_at_k": average_precision_labeled(
            grades, grade_map, k=k, relevant_threshold=answerable_threshold
        ),
        "mean_grade_at_k": mean_grade_at_k(grades, k=k),
    }
