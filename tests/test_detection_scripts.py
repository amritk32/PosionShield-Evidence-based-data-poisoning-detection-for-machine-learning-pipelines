"""Tests for the isolated label-flip and detection-evaluation tools."""

import json

import pandas as pd
import pytest

from scripts.evaluate_detection import (
    compute_metrics,
    evaluate_analytics,
    flagged_rows_by_module,
    load_truth,
    main as evaluate_main,
)
from scripts.inject_label_flips import main as inject_main


def test_inject_label_flips_changes_only_target_and_writes_complete_truth(
    tmp_path,
    capsys,
):
    input_path = tmp_path / "input.csv"
    output_path = tmp_path / "output.csv"
    second_output_path = tmp_path / "second-output.csv"
    input_content = (
        "feature,target,note\n"
        ",a,NA\n"
        "row-1,b,keep\n"
        "row-2,a,\n"
        "row-3,b,unchanged\n"
        "row-4,a,NA\n"
        "row-5,b,keep\n"
        "row-6,a,\n"
        "row-7,b,unchanged\n"
    )
    input_path.write_text(input_content, encoding="utf-8")
    args = [
        "--input",
        str(input_path),
        "--target",
        "target",
        "--fraction",
        "0.375",
        "--seed",
        "9",
    ]

    inject_main([*args, "--output", str(output_path)])
    inject_main([*args, "--output", str(second_output_path)])

    truth_path = tmp_path / "output.csv.truth.json"
    truth = json.loads(truth_path.read_text(encoding="utf-8"))
    original = pd.read_csv(input_path, dtype=str, keep_default_na=False)
    modified = pd.read_csv(output_path, dtype=str, keep_default_na=False)
    repeated = pd.read_csv(second_output_path, dtype=str, keep_default_na=False)
    changed = original.ne(modified)
    changed_positions = changed["target"].to_numpy().nonzero()[0].tolist()

    assert truth == {
        "flipped_positions": changed_positions,
        "n_rows": len(original),
        "target": "target",
        "fraction": 0.375,
        "seed": 9,
    }
    assert len(changed_positions) == round(0.375 * len(original))
    assert not changed.drop(columns=["target"]).to_numpy().any()
    assert all(
        original.at[position, "target"] != modified.at[position, "target"]
        for position in changed_positions
    )
    pd.testing.assert_frame_equal(modified, repeated)
    assert input_path.read_text(encoding="utf-8") == input_content
    assert modified.at[0, "feature"] == ""
    assert modified.at[0, "note"] == "NA"
    output = capsys.readouterr().out
    assert "Rows: 8" in output
    assert "Labels flipped: 3" in output
    assert str(output_path) in output
    assert str(truth_path) in output


def _analytics() -> dict:
    return {
        "dataset_profile": {"row_count": 10},
        "module_status": [
            {"module_name": "iqr", "status": "success"},
            {"module_name": "isolation_forest", "status": "success"},
            {"module_name": "lof", "status": "skipped"},
            {"module_name": "distribution_shift", "status": "failed"},
            {"module_name": "label_consistency", "status": "success"},
            {"module_name": "confident_learning", "status": "skipped"},
            {"module_name": "duplicate_conflicts", "status": "success"},
        ],
        "anomaly_evidence": [
            {
                "detector_name": "iqr",
                "column_name": "first",
                "sample_indices": [0, 1, 2],
            },
            {
                "detector_name": "iqr",
                "column_name": "second",
                "sample_indices": [1, 2, 3],
            },
            {
                "detector_name": "isolation_forest",
                "column_name": "__multivariate__",
                "sample_indices": [4],
            },
        ],
        "integrity_evidence": [
            {"check_name": "label_consistency", "sample_indices": [1, 2]},
            {"check_name": "duplicate_conflicts", "sample_indices": [2, 3]},
        ],
        "integrity_score": 0.6,
        "anomaly_score": 0.2,
    }


def test_evaluate_detection_metrics_unions_and_skipped_module():
    analytics = _analytics()
    flags = flagged_rows_by_module(analytics)
    metrics = compute_metrics({1, 2}, {2, 4}, 10)

    assert flags["iqr"] == {0, 1, 2, 3}
    assert flags["iqr_2plus_cols"] == {1, 2}
    assert flags["lof"] == set()
    assert flags["distribution_shift"] == set()
    assert flags["confident_learning"] == set()
    assert flags["any_integrity"] == {1, 2, 3}
    assert flags["any_signal"] == {0, 1, 2, 3, 4}
    assert metrics == pytest.approx(
        {
            "flagged_count": 2,
            "flagged_fraction": 0.2,
            "true_positives": 1,
            "precision": 0.5,
            "recall": 0.5,
            "f1": 0.5,
            "false_positive_rate": 0.125,
            "lift": 2.5,
        }
    )


def test_evaluate_cli_loads_truth_checks_row_count_and_writes_json(tmp_path, capsys):
    truth_path = tmp_path / "flips.truth.json"
    truth_document = {
        "flipped_positions": [2, 4],
        "n_rows": 10,
        "target": "label",
        "fraction": 0.2,
        "seed": 42,
    }
    truth_path.write_text(json.dumps(truth_document), encoding="utf-8")
    analytics_path = tmp_path / "analytics.json"
    analytics = _analytics()
    analytics_path.write_text(json.dumps(analytics), encoding="utf-8")
    output_path = tmp_path / "report.json"

    assert load_truth(truth_path) == {2, 4}
    report = evaluate_analytics(analytics, truth_document)
    assert report["poisoned_rows"] == 2
    assert report["modules"]["lof"]["status"] == "skipped"
    assert report["modules"]["lof"]["flagged_count"] == 0

    with pytest.raises(ValueError, match="same dataset"):
        evaluate_analytics(analytics, {**truth_document, "n_rows": 11})

    clean_analytics = {**analytics, "integrity_evidence": [], "anomaly_evidence": []}
    clean_path = tmp_path / "clean.json"
    clean_path.write_text(json.dumps(clean_analytics), encoding="utf-8")
    evaluate_main(
        [
            "--analytics",
            str(analytics_path),
            "--truth",
            str(truth_path),
            "--clean-analytics",
            str(clean_path),
            "--output-json",
            str(output_path),
        ]
    )

    table_output = capsys.readouterr().out
    assert "Poisoned rows: 2 / 10" in table_output
    assert "Clean vs flipped run" in table_output
    saved_report = json.loads(output_path.read_text(encoding="utf-8"))
    assert saved_report["modules"]["label_consistency"]["true_positives"] == 1
    assert saved_report["clean_comparison"][0]["integrity_score_clean"] == 0.6
