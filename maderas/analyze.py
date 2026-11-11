"""Projection and similarities without fitting transformations on the test set."""

from __future__ import annotations

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.metrics.pairwise import cosine_similarity

from .classify import BlockFeatures
from .common import fresh_directory, read_json, run_path, write_json
from .features import load_vectors


def mean_or_none(values):
    return float(np.mean(values)) if len(values) else None


def matrix_plot(matrix, labels, path, title, vmin=None, vmax=None):
    size = max(6, min(18, len(labels) * 0.16))
    fig, ax = plt.subplots(figsize=(size, size))
    im = ax.imshow(matrix, cmap="viridis", vmin=vmin, vmax=vmax)
    ax.set_xticks(range(len(labels)), labels, rotation=90, fontsize=5 if len(labels) > 25 else 8)
    ax.set_yticks(range(len(labels)), labels, fontsize=5 if len(labels) > 25 else 8)
    ax.set_title(title)
    fig.colorbar(im, ax=ax, shrink=0.7)
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def analyze(cfg):
    frame, schema = load_vectors(cfg)
    if cfg["classifier"].get("target") == "genus":
        from .classify import scientific_genus
        representation = cfg["classifier"].get("select_representation", "dino")
        frame = frame.copy()
        frame["genus"] = frame.species_name.map(scientific_genus)
        train = frame.loc[frame.split.eq("train")]
        selected = frame.loc[frame.split.eq(cfg["analysis"]["split"])].copy()
        out = fresh_directory(run_path(cfg, "analysis"))
        transformer = BlockFeatures(representation).fit(train)
        pca = PCA(n_components=2).fit(transformer.transform(train))
        xy = pca.transform(transformer.transform(selected))
        selected[["PC1", "PC2"]] = xy
        selected.to_csv(out / "genus_pca.csv", index=False)
        fig, ax = plt.subplots(figsize=(10, 7))
        for genus in sorted(selected.genus.unique()):
            mask = selected.genus.eq(genus).to_numpy()
            ax.scatter(xy[mask, 0], xy[mask, 1], label=genus, alpha=.7)
        ax.legend(fontsize=8)
        ax.set(title=f"{representation} genus PCA (fitted on train only)", xlabel="PC1", ylabel="PC2")
        fig.tight_layout(); fig.savefig(out / "genus_pca.png", dpi=160); plt.close(fig)
        confusion = pd.read_csv(run_path(cfg, "classifiers", "confusion_matrix.csv"), index_col=0)
        matrix_plot(confusion.to_numpy(), confusion.columns, out / "genus_confusion.png", "Genus: true rows / predicted columns")
        write_json(out / "summary.json", {"target": "genus", "split": cfg["analysis"]["split"],
                   "pca_explained_variance": pca.explained_variance_ratio_.tolist()})
        print(f"Genus analysis saved in {out}")
        return
    train = frame[frame.split == "train"].copy()
    selected = frame[frame.split == cfg["analysis"]["split"]].copy().reset_index(drop=True)
    if len(selected) < 2:
        raise ValueError("At least two images are required for the analysis.")
    out = fresh_directory(run_path(cfg, "analysis"))
    labels = selected.species_id.to_numpy()
    species = sorted(set(labels))
    summaries = {}
    for representation in (("dino",) if cfg["data"].get("mode") == "dino" else ("yolo", "dino", "fusion")):
        directory = out / representation
        directory.mkdir()
        transformer = BlockFeatures(representation).fit(train)
        x_train, x = transformer.transform(train), transformer.transform(selected)
        pca = PCA(n_components=2, svd_solver="full").fit(x_train)
        coordinates = pca.transform(x)
        projected = selected[["image_id", "file_name", "species_id", "species_name", "split"]].copy()
        projected[["PC1", "PC2"]] = coordinates
        projected.to_csv(directory / "pca_coordinates.csv", index=False)
        joblib.dump({"transformer": transformer, "pca": pca}, directory / "projection.joblib")
        explained = np.nan_to_num(pca.explained_variance_ratio_, nan=0.0).tolist()
        fig, ax = plt.subplots(figsize=(9, 7))
        colors = np.array([species.index(value) for value in labels])
        scatter = ax.scatter(*coordinates.T, c=colors, cmap="turbo", s=24, alpha=0.8)
        if len(species) <= 12:
            handles, _ = scatter.legend_elements(num=list(range(len(species))))
            ax.legend(handles, species, title="Species", fontsize=8)
        else:
            bar = fig.colorbar(scatter, ax=ax)
            ticks = np.linspace(0, len(species) - 1, 8, dtype=int)
            bar.set_ticks(ticks)
            bar.set_ticklabels([species[i] for i in ticks])
            bar.set_label("Species (complete identifiers in CSV)")
        ax.set(xlabel=f"PC1 ({explained[0]:.1%} training variance)", ylabel=f"PC2 ({explained[1]:.1%} variance train)",
               title=f"{representation} | {cfg['analysis']['split']} | PCA adjusted in train")
        fig.tight_layout(); fig.savefig(directory / "pca.png", dpi=160); plt.close(fig)
        similarity = cosine_similarity(x)
        distance = 1 - similarity
        ids = selected.image_id.astype(str).tolist()
        pd.DataFrame(similarity, index=ids, columns=ids).to_csv(directory / "image_cosine_similarity.csv")
        selected[["image_id", "file_name", "species_id", "species_name"]].to_csv(directory / "image_index.csv", index=False)
        centroids = np.stack([x[labels == name].mean(axis=0) for name in species])
        species_similarity = cosine_similarity(centroids)
        pd.DataFrame(species_similarity, index=species, columns=species).to_csv(directory / "species_cosine_similarity.csv")
        matrix_plot(species_similarity, species, directory / "species_similarity.png", f"Cosine similarity between species: {representation}", -1, 1)
        a, b = np.triu_indices(len(x), 1)
        same_species = labels[a] == labels[b]
        intra, inter = distance[a[same_species], b[same_species]], distance[a[~same_species], b[~same_species]]
        fig, ax = plt.subplots(figsize=(8, 5))
        if len(intra):
            ax.hist(intra, bins=25, density=True, alpha=0.65, label=f"Same species (n={len(intra)})")
        if len(inter):
            ax.hist(inter, bins=25, density=True, alpha=0.5, label=f"Different species (n={len(inter)})")
        ax.set(xlabel="Cosine distance (lower = more similar)", ylabel="Density", title=f"Image similarity: {representation}")
        ax.legend(); fig.tight_layout(); fig.savefig(directory / "intra_inter.png", dpi=160); plt.close(fig)
        per_species = []
        for i, name in enumerate(species):
            indices = np.flatnonzero(labels == name)
            u, v = np.triu_indices(len(indices), 1)
            own = distance[indices[u], indices[v]]
            other_order = np.argsort(-species_similarity[i], kind="stable")
            other_order = other_order[other_order != i]
            per_species.append({"species_id": name, "n_images": len(indices), "n_intra_pairs": len(own),
                                "mean_intra_distance": mean_or_none(own),
                                "nearest_species": species[other_order[0]] if len(other_order) else None,
                                "nearest_species_similarity": float(species_similarity[i, other_order[0]]) if len(other_order) else None})
        pd.DataFrame(per_species).to_csv(directory / "within_species.csv", index=False)
        summaries[representation] = {
            "split": cfg["analysis"]["split"], "n_images": len(x), "n_species": len(species),
            "zero_vectors": int((np.linalg.norm(x, axis=1) == 0).sum()),
            "mean_intra_distance": mean_or_none(intra), "mean_inter_distance": mean_or_none(inter),
            "intra_pairs": len(intra), "inter_pairs": len(inter),
            "silhouette_cosine": float(silhouette_score(x, labels, metric="cosine")) if 1 < len(species) < len(x) else None,
            "pca_explained_variance_train": explained,
            "note": "Similarity is descriptive, not a same-species probability; the pairs are not independent."}
    write_json(out / "similarity_summary.json", summaries)
    counts = pd.read_csv(run_path(cfg, "dataset", "species_by_split.csv"), dtype={"species_id": str})
    fig, ax = plt.subplots(figsize=(10, max(4, len(counts) * 0.2)))
    counts.set_index("species_id")[["train", "val", "test"]].plot.barh(stacked=True, ax=ax)
    ax.set(xlabel="Number of species", ylabel="Species", title="Stratified split by species")
    fig.tight_layout(); fig.savefig(out / "split_balance.png", dpi=160); plt.close(fig)
    confusion_path = run_path(cfg, "classifiers", "confusion_matrix.csv")
    if confusion_path.is_file():
        confusion = pd.read_csv(confusion_path, index_col=0)
        names = [str(value).zfill(4) for value in confusion.columns]
        values = confusion.to_numpy()
        normalized = values / np.maximum(values.sum(axis=1, keepdims=True), 1)
        matrix_plot(normalized, names, out / "test_confusion_normalized.png", "Test: true rows, predicted columns", 0, 1)
    text = ["# Vector analysis", "", f"Split: **{cfg['analysis']['split']}**. Preprocessing and PCA fitted exclusively on train.", "",
            "| Vector | Distance inside species | Distance of species  |", "|---|---:|---:|"]
    for name, score in summaries.items():
        def fmt(value):
            return "Not available" if value is None else f"{value:.4f}"
        text.append(f"| {name} | {fmt(score['mean_intra_distance'])} | {fmt(score['mean_inter_distance'])} |")
    text += ["", "A smaller distance means more similar vectors. The global mean is weighted by the number of pairs; check within_species.csv to inspect each species.",
             "PCA projects only part of the variance; visual separation does not replace test metrics.",
             "A species with only a single image has no estimable intraspecies distance. Null vectors are accounted for in the JSON.",
             "Vectors come from predictions, not ground truth annotations. Without specimen IDs, dependency between photos cannot be ruled out."]
    (out / "README.md").write_text("\n".join(text) + "\n", encoding="utf-8")
    print(f"Analysis saved in {out}")
    return summaries
