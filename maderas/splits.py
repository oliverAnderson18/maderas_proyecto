"""Stratification by species and anatomical coverage search."""

from __future__ import annotations

import numpy as np
import pandas as pd

SPLITS = ("train", "val", "test")


def quotas(n, fractions, minimum=1):
    """
    At least one independent group per species and split. It works with one species.
    """
    if n < 3 * minimum:
        raise ValueError(f"A species has only {n} distinct image groups; it cannot be in all three splits.")
    target = np.asarray(fractions) * n
    result = np.maximum(minimum, np.floor(target).astype(int))
    while result.sum() < n:
        result[np.argmax(target - result)] += 1
    while result.sum() > n:
        available = np.where(result > minimum, result - target, -np.inf)
        result[np.argmax(available)] -= 1
    return result


def species_quotas(group_counts, fractions):
    """
    Adjust species-level rounding to also respect the overall split sizes. It works with all species
    """
    allocation = np.stack([quotas(n, fractions) for n in group_counts])
    target_global = quotas(sum(group_counts), fractions, minimum=len(group_counts))
    ideal = np.asarray(group_counts)[:, None] * np.asarray(fractions)
    # Transferring a group within a species preserves its presence across each split.
    while not np.array_equal(allocation.sum(axis=0), target_global):
        difference = allocation.sum(axis=0) - target_global
        donor = int(np.argmax(difference))
        recipient = int(np.argmin(difference))
        candidates = np.flatnonzero(allocation[:, donor] > 1)
        costs = []
        for row in candidates:
            before = allocation[row] - ideal[row]
            after = before.copy(); after[donor] -= 1; after[recipient] += 1
            costs.append(float(np.sum(after**2) - np.sum(before**2)))
        chosen = candidates[int(np.argmin(costs))]
        allocation[chosen, donor] -= 1
        allocation[chosen, recipient] += 1
    return allocation


def balanced_splits(frame, presence, fractions, seed, attempts):
    """
    Keeps exact duplicates together; selects the best coverage among reproducible assignments. 
    The species quota is mandatory. Feature coverage is an additional objective,
    not a mathematically possible guarantee for very rare classes.

    Attempts: It tries x amount of attempts and selects the best balanced one
    """
    frame = frame.reset_index(drop=True)
    grouped = frame.groupby("sha256", sort=True)
    for digest, rows in grouped:
        if rows.species_id.nunique() != 1:
            raise ValueError(f"The same image ({digest}) has different species: review the data.")
    group_rows = {key: rows.index.to_numpy() for key, rows in grouped}
    by_species = {}
    for species, rows in frame.groupby("species_id", sort=True):
        groups = sorted(rows.sha256.unique())
        try:
            sizes = quotas(len(groups), fractions)
        except ValueError as error:
            raise ValueError(f"Species {species}: {error}") from error
        by_species[species] = (groups, sizes)
    allocations = species_quotas([len(groups) for groups, _ in by_species.values()], fractions)
    by_species = {species: (groups, allocations[i]) for i, (species, (groups, _)) in enumerate(by_species.items())}
    support = presence.sum(axis=0)
    rng = np.random.default_rng(seed)
    best_score, best = float("inf"), None
    for _ in range(max(1, int(attempts))):
        assignment = np.full(len(frame), -1, dtype=int)
        for groups, sizes in by_species.values():
            shuffled = rng.permutation(groups)
            for split_index, keys in enumerate(np.split(shuffled, np.cumsum(sizes)[:-1])):
                for key in keys:
                    assignment[group_rows[key]] = split_index
        counts = np.stack([presence[assignment == i].sum(axis=0) for i in range(3)])
        expected = np.asarray(fractions)[:, None] * support
        deviation = np.mean(((counts - expected) / np.maximum(support, 1)) ** 2)
        # Train takes priority; val/test attempt to cover traits present in at least three images.
        score = 100 * np.count_nonzero((counts[0] == 0) & (support > 0))
        score += 10 * np.count_nonzero((counts[1:] == 0) & (support >= 3)) + deviation
        if score < best_score:
            best_score, best = float(score), assignment.copy()
    result = np.array(SPLITS)[best]
    # Invariant: an exact duplicate never appears on both sides of a split.
    check = pd.DataFrame({"hash": frame.sha256, "split": result})
    assert check.groupby("hash").split.nunique().max() == 1
    return result, best_score
