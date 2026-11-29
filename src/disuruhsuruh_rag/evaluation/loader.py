"""Dataset loading utilities for evaluation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Union

from disuruhsuruh_rag.evaluation.models import EvaluationDataset


def load_evaluation_dataset(dataset_path: Union[str, Path]) -> EvaluationDataset:
    """Loads and validates an evaluation dataset from a JSON file.

    Args:
        dataset_path: Path to the JSON file containing the evaluation dataset.

    Returns:
        Validated EvaluationDataset instance.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If JSON is invalid or fails schema validation.
    """
    path = Path(dataset_path)
    if not path.exists():
        raise FileNotFoundError(f"Evaluation dataset file not found: {path.resolve()}")

    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except json.JSONDecodeError as e:
        raise ValueError(f"Failed to parse JSON evaluation dataset at {path}: {e}") from e

    return EvaluationDataset.model_validate(data)
