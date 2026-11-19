"""Confidence operating modes fitted from saved training-only LOSO/LOGO scores."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .common import read_json


MODES = ("accuracy90", "reject90")
EVALUATIONS = ("external_evaluation_internal_open_test", "external_evaluation_eutr_100",
               "external_evaluation_no_eutr")
TARGET = 0.90
ABOVE_MAX_CONFIDENCE = float(np.nextafter(1.0, np.inf))


def choose_mode(calibration, mode):
    if mode not in MODES:
        raise ValueError(f"Unknown rejection mode: {mode}")
    known = calibration.kind.eq("known_loso").to_numpy()
    unknown = calibration.kind.eq("unknown_logo_proxy").to_numpy()
    confidence = calibration.confidence.to_numpy(float)
    if (not known.any() or not unknown.any() or not (known | unknown).all()
            or not np.all((0 <= confidence) & (confidence <= 1))):
        raise ValueError("Both LOSO and LOGO confidence predictions are required.")
    correct = known & calibration.correct.to_numpy(bool)
    rows = []
    thresholds = np.unique(np.r_[0.0, confidence, np.nextafter(confidence, np.inf), ABOVE_MAX_CONFIDENCE])
    for threshold in thresholds:
        accepted = confidence >= threshold
        accepted_count = int(accepted.sum())
        correct_count = int((accepted & correct).sum())
        unknown_rejection = float((~accepted[unknown]).mean())
        accuracy = correct_count / accepted_count if accepted_count else None
        feasible = (accuracy is not None and accuracy >= TARGET
                    if mode == "accuracy90" else unknown_rejection >= TARGET)
        rows.append(dict(threshold=float(threshold), feasible=feasible,
                         accepted_images=accepted_count, correct_accepted_images=correct_count,
                         accepted_accuracy=accuracy, unknown_rejection=unknown_rejection))
    feasible = [row for row in rows if row["feasible"]]
    if mode == "accuracy90":
        # Keep as many correct identifications as possible. Prefer fewer false
        # identifications when two thresholds keep exactly the same correct ones.
        pick = max(feasible, key=lambda row: (row["correct_accepted_images"],
                                             row["accepted_accuracy"], -row["threshold"])) if feasible else rows[-1]
    else:
        # Among thresholds meeting the rejection target retain the most correct
        # identifications; the lower threshold resolves ties and avoids extra abstention.
        pick = max(feasible, key=lambda row: (row["correct_accepted_images"], -row["threshold"]))
    return dict(method="confidence_operating_mode", mode=mode, target=TARGET, **pick,
                known_images=int(known.sum()), unknown_proxy_images=int(unknown.sum()),
                note="Image-level calibration on training-only LOSO and LOGO predictions. "
                     "Accuracy depends on the mixture of known and proxy unknown images. "
                     "The calibration target is not an external guarantee.")


def mode_rejector(directory, candidate, mode):
    from .classify import ConfidenceGenusRejector

    calibration = pd.read_csv(directory / f"{candidate}_calibration.csv", float_precision="round_trip")
    settings = choose_mode(calibration, mode)
    rejector = ConfidenceGenusRejector(settings["threshold"])
    rejector.calibration_ = settings
    return rejector


def replay_evaluation(detail, summary, rejector):
    from .evaluation_categories import category_metrics

    known = detail.genus_supported.to_numpy(bool)
    correct = known & detail.genus_correct.to_numpy(bool)
    confidence = detail.confidence.to_numpy(float)
    novelty = rejector.predict_details(detail, detail.predicted_genus, probabilities=confidence[:, None])
    detail = detail.assign(**{column: novelty[column] for column in novelty})
    accepted = detail.genus_accepted.to_numpy(bool)
    correct_accepted = correct & accepted
    rejected_unknown = ~known & ~accepted
    known_success = float(correct_accepted[known].mean()) if known.any() else None
    unknown_rejection = float(rejected_unknown[~known].mean()) if (~known).any() else None
    summary = dict(summary, rejection_enabled=True, genus_rejection_metric="confidence",
                   genus_rejection_threshold=rejector.threshold_, genus_rejection_calibration=rejector.calibration_,
                   accepted_images=int(accepted.sum()), correct_accepted_images=int(correct_accepted.sum()),
                   accepted_accuracy=float(correct[accepted].mean()) if accepted.any() else None,
                   accepted_known_accuracy=float(correct[known & accepted].mean()) if (known & accepted).any() else None,
                   known_coverage=float(accepted[known].mean()) if known.any() else None,
                   known_correct_retention=float(accepted[correct].mean()) if correct.any() else None,
                   known_correct_accepted_fraction=known_success, unknown_rejection_rate=unknown_rejection,
                   open_set_accuracy=float((correct_accepted | rejected_unknown).mean()) if len(detail) else None,
                   balanced_open_set_score=(known_success + unknown_rejection) / 2
                   if known_success is not None and unknown_rejection is not None else None,
                   note=rejector.calibration_["note"])
    if "evaluation_category" in detail:
        summary["evaluation_categories"] = category_metrics(detail)
    return detail, summary


def main():
    from .classify import save_genus_results

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path, help="Path to the existing experiment under artifacts/")
    parser.add_argument("--models", nargs="+", help="Defaults to the classifier selected by LOSO.")
    args = parser.parse_args()
    experiment = args.experiment
    selection = read_json(experiment / "classifiers" / "selection.json")
    if selection["target"] != "genus":
        parser.error("The operating modes require a direct genus experiment.")
    candidates = list(dict.fromkeys(args.models or [selection["candidate"]]))
    directory = experiment / "genus_rejection"
    metadata = read_json(directory / "metadata.json")
    if metadata["vectors_sha256"] != selection["vectors_sha256"]:
        parser.error("The saved calibration belongs to different training vectors.")
    if metadata["settings"].get("method") != "confidence" or not metadata["settings"].get("calibrate_confidence"):
        parser.error("The experiment requires saved LOSO/LOGO confidence calibration.")
    for mode in MODES:
        rejectors = {candidate: mode_rejector(directory, candidate, mode) for candidate in candidates}
        for evaluation in EVALUATIONS:
            output = experiment / f"{evaluation}_{mode}"
            summaries = []
            for candidate, rejector in rejectors.items():
                source = experiment / evaluation / candidate
                detail = pd.read_csv(source / "external_predictions.csv", float_precision="round_trip")
                detail, summary = replay_evaluation(detail, read_json(source / "summary.json"), rejector)
                save_genus_results(output / candidate, detail, summary)
                if "evaluation_categories" in summary:
                    pd.DataFrame(summary["evaluation_categories"]).to_csv(
                        output / candidate / "category_metrics.csv", index=False)
                summaries.append(summary)
            pd.DataFrame(summaries).to_csv(output / "model_comparison.csv", index=False)
            print(output, flush=True)


if __name__ == "__main__":
    main()
