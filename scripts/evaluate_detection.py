"""Evaluate integrity-evidence row positions against injected-label ground truth."""

import argparse
import json
from pathlib import Path

INTEGRITY_CHECKS = (
    "label_consistency",
    "confident_learning",
    "feature_target",
    "correlation_check",
    "duplicate_conflicts",
)


def _metrics(
    predicted_positions: set[int],
    truth_positions: set[int],
) -> tuple[float, float, float]:
    true_positives = len(predicted_positions & truth_positions)
    precision = (
        true_positives / len(predicted_positions) if predicted_positions else 0.0
    )
    recall = true_positives / len(truth_positions) if truth_positions else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )
    return precision, recall, f1


def evaluate_detection(
    analytics_path: Path,
    truth_path: Path,
) -> dict[str, tuple[float, float, float]]:
    """Return per-check and union precision, recall, and F1 scores."""
    analytics = json.loads(analytics_path.read_text(encoding="utf-8"))
    truth_data = json.loads(truth_path.read_text(encoding="utf-8"))
    if not isinstance(analytics, dict):
        raise ValueError("Analytics JSON must contain an object.")
    if not isinstance(truth_data, list) or any(
        not isinstance(position, int) or isinstance(position, bool) or position < 0
        for position in truth_data
    ):
        raise ValueError("Truth JSON must contain a list of non-negative row positions.")

    evidence = analytics.get("integrity_evidence", [])
    if not isinstance(evidence, list):
        raise ValueError("Analytics integrity_evidence must be a list.")

    positions_by_check: dict[str, set[int]] = {}
    for item in evidence:
        if not isinstance(item, dict):
            raise ValueError("Each integrity evidence item must be an object.")
        check_name = item.get("check_name")
        sample_indices = item.get("sample_indices", [])
        if not isinstance(check_name, str) or not isinstance(sample_indices, list):
            raise ValueError("Integrity evidence needs check_name and sample_indices.")
        if any(
            not isinstance(position, int)
            or isinstance(position, bool)
            or position < 0
            for position in sample_indices
        ):
            raise ValueError("Evidence sample_indices must be non-negative row positions.")
        positions_by_check.setdefault(check_name, set()).update(sample_indices)

    check_names = sorted(set(INTEGRITY_CHECKS) | set(positions_by_check))
    truth_positions = set(truth_data)
    results = {
        check_name: _metrics(positions_by_check.get(check_name, set()), truth_positions)
        for check_name in check_names
    }
    union_positions = set().union(*positions_by_check.values())
    results["all_evidence_union"] = _metrics(union_positions, truth_positions)
    return results


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("analytics_json", type=Path, help="Analytics output JSON.")
    parser.add_argument("truth_json", type=Path, help="Label-flip truth JSON.")
    args = parser.parse_args(argv)

    try:
        results = evaluate_detection(args.analytics_json, args.truth_json)
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        parser.error(str(exc))

    for check_name, (precision, recall, f1) in results.items():
        print(
            f"{check_name}: precision={precision:.3f} "
            f"recall={recall:.3f} f1={f1:.3f}"
        )


if __name__ == "__main__":
    main()
