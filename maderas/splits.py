"""Stratification by species and anatomical coverage search."""

from __future__ import annotations

import numpy as np
import pandas as pd

SPLITS = ("train", "val", "test")


def genus_splits(frame, fractions, seed, *, strategy="three_way", scope="min_three",
                 test_specimens=None):
    """Split whole catalog specimens; singletons are train-only in all-genera mode."""
    if strategy not in ("three_way", "train_test"):
        raise ValueError("split.genus_strategy must be three_way or train_test.")
    if scope not in ("min_three", "all"):
        raise ValueError("split.genus_scope must be min_three or all.")
    if test_specimens is not None and (
        strategy != "train_test" or not isinstance(test_specimens, dict)
    ):
        raise ValueError("split.genus_test_specimens requires train_test and a mapping of genus to specimen IDs.")
    frame = frame.copy()
    frame["genus"] = frame.species_name.str.strip().str.split().str[0]
    if frame.genus.isna().any() or frame.genus.str.fullmatch(r"[A-Z][a-z]+").eq(False).any():
        raise ValueError("Missing or invalid genus in species_map.")
    frame["specimen_id"] = frame.species_id.astype(str)
    if frame.groupby("specimen_id").genus.nunique().max() != 1:
        raise ValueError("A specimen has multiple genera.")
    if frame.groupby("sha256").specimen_id.nunique().max() != 1:
        raise ValueError("Identical files have different specimen IDs; resolve the specimen metadata first.")
    counts = frame.groupby("genus").specimen_id.nunique()
    minimum = 3 if scope == "min_three" else 1
    excluded = frame.loc[frame.genus.map(counts).lt(minimum)].copy()
    frame = frame.loc[frame.genus.map(counts).ge(minimum)].reset_index(drop=True)
    if frame.genus.nunique() < 2:
        raise ValueError("Genus mode needs at least two eligible genera.")
    rng = np.random.default_rng(seed)
    frame["split"] = ""
    # Quotas count physical specimens, never photographs or synthetic views.
    for genus, rows in frame.groupby("genus", sort=True):
        specimens = rng.permutation(sorted(rows.specimen_id.unique()))
        if strategy == "train_test":
            # Closest feasible 2:1 ratio. A one-specimen genus cannot have an
            # independent test specimen, so it contributes to training only.
            test_size = min(len(specimens) - 1, max(1, int(np.rint(len(specimens) / 3))))
            frame.loc[frame.specimen_id.isin(specimens[:len(specimens) - test_size]), "split"] = "train"
            if test_size:
                frame.loc[frame.specimen_id.isin(specimens[-test_size:]), "split"] = "test"
        else:
            sizes = quotas(len(specimens), fractions)
            for name, ids in zip(SPLITS, np.split(specimens, np.cumsum(sizes)[:-1])):
                frame.loc[frame.specimen_id.isin(ids), "split"] = name
    for genus, ids in (test_specimens or {}).items():
        rows = frame.genus.eq(genus)
        available = set(frame.loc[rows, "specimen_id"])
        expected_count = frame.loc[rows & frame.split.eq("test"), "specimen_id"].nunique()
        if (not available or not isinstance(ids, list) or
                not all(isinstance(specimen, str) for specimen in ids) or
                len(ids) != expected_count or len(set(ids)) != expected_count or
                not set(ids).issubset(available)):
            raise ValueError(f"Invalid test specimens for {genus}: expected {expected_count} "
                             f"distinct quoted IDs from {sorted(available)}.")
        frame.loc[rows, "split"] = "train"
        frame.loc[rows & frame.specimen_id.isin(ids), "split"] = "test"
    validate_genus_splits(frame, strategy=strategy, scope=scope)
    return frame, excluded


def validate_genus_splits(frame, *, strategy="three_way", scope="min_three"):
    """Fail closed when a stale or photo-level split reaches genus training."""
    expected = set(SPLITS if strategy == "three_way" else ("train", "test"))
    if frame.empty or set(frame.split) != expected:
        raise ValueError(f"Genus {strategy} training requires exactly {sorted(expected)} splits.")
    if frame.groupby("specimen_id").split.nunique().max() != 1:
        raise ValueError("Specimen leakage across splits.")
    if frame.groupby("sha256").split.nunique().max() != 1:
        raise ValueError("Duplicate leakage across splits.")
    catalogs = [set(frame.loc[frame.split.eq(name), "genus"]) for name in (SPLITS if strategy == "three_way" else ("train", "test"))]
    if strategy == "three_way" and not catalogs[0] == catalogs[1] == catalogs[2]:
        raise ValueError("Every trained genus must occur in every split.")
    if strategy == "train_test" and (not catalogs[1].issubset(catalogs[0]) or
                                     (scope == "min_three" and catalogs[0] != catalogs[1])):
        raise ValueError("Test contains a genus absent from training, or an eligible genus is missing from test.")
    if strategy == "train_test":
        for genus, rows in frame.groupby("genus"):
            n = rows.specimen_id.nunique()
            if scope == "min_three" and n < 3:
                raise ValueError(f"Genus {genus} has fewer than three specimens.")
            expected_test = min(n - 1, max(1, int(np.rint(n / 3))))
            actual_test = rows.loc[rows.split.eq("test"), "specimen_id"].nunique()
            if actual_test != expected_test:
                raise ValueError(f"Genus {genus} has {actual_test} test specimens; expected {expected_test} for the 2:1 split.")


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
