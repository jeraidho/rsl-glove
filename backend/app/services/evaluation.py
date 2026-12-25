from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from app.schemas.evaluation import Evaluation, Selection
from app.services.inference import BACKEND, Predictor


def evaluate_model(
    model: Predictor,
    selection: Selection,
    *,
    data_dir: Path = BACKEND / "data",
    batch_size: int = 128,
) -> Evaluation:
    if batch_size < 1:
        raise ValueError("Размер пакета должен быть положительным")

    path = data_dir / selection.version / f"{selection.split}.npz"

    with np.load(path, allow_pickle=False) as data:
        x = data["x"].astype(np.float32, copy=False)
        y = data["y"]

    predictions = np.concatenate(
        [
            model.probabilities(x[i : i + batch_size]).argmax(axis=1)
            for i in range(0, len(x), batch_size)
        ]
    )

    return Evaluation(
        version=selection.version,
        split=selection.split,
        n_samples=len(x),
        accuracy=float(accuracy_score(y, predictions)),
        macro_f1=float(f1_score(y, predictions, average="macro", zero_division=0)),
    )
