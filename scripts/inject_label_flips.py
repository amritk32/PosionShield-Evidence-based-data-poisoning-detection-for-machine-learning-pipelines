"""Inject seeded classification-label changes into a CSV dataset."""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_ingestion.validators import read_dataset_csv

DEFAULT_FRACTION = 0.05
MIN_FRACTION = 0.0
MAX_FRACTION = 1.0
MIN_TARGET_CLASSES = 2


def inject_label_flips(
    input_path: Path,
    target_column: str,
    fraction: float,
    seed: int,
    output_path: Path,
) -> list[int]:
    """Write a copy of the input with seeded label flips and separate ground truth."""
    if not math.isfinite(fraction) or not MIN_FRACTION <= fraction <= MAX_FRACTION:
        raise ValueError("fraction must be between 0 and 1.")
    truth_path = Path(f"{output_path}.truth.json")
    input_resolved = input_path.resolve()
    if input_resolved in {output_path.resolve(), truth_path.resolve()}:
        raise ValueError("Output path must differ from the input path.")

    dataframe = read_dataset_csv(input_path)
    if target_column not in dataframe.columns:
        raise ValueError(f"Target column '{target_column}' was not found.")

    target = dataframe[target_column]
    classes = target.dropna().drop_duplicates().tolist()
    if len(classes) < MIN_TARGET_CLASSES:
        raise ValueError("Target column must contain at least two non-missing classes.")

    requested_count = int(round(fraction * len(dataframe.index)))
    eligible_positions = np.flatnonzero(target.notna().to_numpy())
    if requested_count > len(eligible_positions):
        raise ValueError("Requested flip count exceeds the number of non-missing labels.")

    random = np.random.default_rng(seed)
    flipped_positions = sorted(
        int(position)
        for position in random.choice(
            eligible_positions,
            size=requested_count,
            replace=False,
        )
    )

    modified = dataframe.copy(deep=True)
    modified[target_column] = modified[target_column].astype(object)
    target_position = modified.columns.get_loc(target_column)
    for row_position in flipped_positions:
        current_value = target.iloc[row_position]
        alternatives = [value for value in classes if value != current_value]
        replacement = alternatives[int(random.integers(len(alternatives)))]
        modified.iat[row_position, target_position] = replacement

    output_path.parent.mkdir(parents=True, exist_ok=True)
    modified.to_csv(output_path, index=False)
    truth_path.write_text(
        json.dumps(flipped_positions, indent=2) + "\n",
        encoding="utf-8",
    )
    return flipped_positions


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Input CSV file.")
    parser.add_argument("--target", required=True, help="Target column to flip.")
    parser.add_argument(
        "--fraction",
        type=float,
        default=DEFAULT_FRACTION,
        help=f"Fraction of rows to flip (default: {DEFAULT_FRACTION}).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed (default: 42).",
    )
    parser.add_argument("--output", type=Path, required=True, help="Output CSV file.")
    args = parser.parse_args(argv)

    try:
        flipped_positions = inject_label_flips(
            args.input,
            args.target,
            args.fraction,
            args.seed,
            args.output,
        )
    except ValueError as exc:
        parser.error(str(exc))

    print(f"Flipped {len(flipped_positions)} labels.")


if __name__ == "__main__":
    main()
