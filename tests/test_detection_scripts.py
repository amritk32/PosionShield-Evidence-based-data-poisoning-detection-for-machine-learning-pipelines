"""Tests for the label-flip and detection-evaluation command-line tools."""

import json

import pandas as pd

from data_ingestion.validators import read_dataset_csv
from scripts.evaluate_detection import main as evaluate_main
from scripts.inject_label_flips import main as inject_main


def test_inject_label_flips_writes_seeded_output_and_separate_truth(tmp_path, capsys):
    input_path = tmp_path / "input.csv"
    output_path = tmp_path / "output.csv"
    input_content = "feature,target\n" + "".join(
        f"{index},{'a' if index % 2 == 0 else 'b'}\n"
        for index in range(20)
    )
    input_path.write_text(input_content, encoding="utf-8")

    inject_main(
        [
            "--input",
            str(input_path),
            "--target",
            "target",
            "--fraction",
            "0.25",
            "--seed",
            "9",
            "--output",
            str(output_path),
        ]
    )

    flipped_positions = json.loads(
        (tmp_path / "output.csv.truth.json").read_text(encoding="utf-8")
    )
    original = read_dataset_csv(input_path)
    modified = read_dataset_csv(output_path)

    assert len(flipped_positions) == 5
    assert all(
        original.at[position, "target"] != modified.at[position, "target"]
        for position in flipped_positions
    )
    assert input_path.read_text(encoding="utf-8") == input_content
    assert capsys.readouterr().out == "Flipped 5 labels.\n"


def test_evaluate_detection_reports_per_check_and_union_scores(tmp_path, capsys):
    analytics_path = tmp_path / "analytics.json"
    truth_path = tmp_path / "output.csv.truth.json"
    analytics_path.write_text(
        json.dumps(
            {
                "integrity_evidence": [
                    {
                        "check_name": "label_consistency",
                        "sample_indices": [1, 2],
                    },
                    {
                        "check_name": "duplicate_conflicts",
                        "sample_indices": [2, 3],
                    },
                    {
                        "check_name": "feature_target",
                        "sample_indices": [],
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    truth_path.write_text("[2, 4]", encoding="utf-8")

    evaluate_main([str(analytics_path), str(truth_path)])

    output = capsys.readouterr().out
    assert "label_consistency: precision=0.500 recall=0.500 f1=0.500" in output
    assert "duplicate_conflicts: precision=0.500 recall=0.500 f1=0.500" in output
    assert "all_evidence_union: precision=0.333 recall=0.500 f1=0.400" in output
    assert "confident_learning: precision=0.000 recall=0.000 f1=0.000" in output
