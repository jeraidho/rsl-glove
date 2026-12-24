from string import ascii_lowercase

import numpy as np
import pandas as pd
from numpy.typing import NDArray

Signal = NDArray[np.float32]

WINDOW = 150  # колво отчетов для жеста

LABELS = list(ascii_lowercase)  # алфавит англ

FLEX = [f"flex_{i}" for i in range(1, 6)]  # каналы сенсорных данных

SENSORS = FLEX + [
    "Qw",
    "Qx",
    "Qy",
    "Qz",
    "GYRx",
    "GYRy",
    "GYRz",
    "ACCx",
    "ACCy",
    "ACCz",
    "ACCx_body",
    "ACCy_body",
    "ACCz_body",
    "ACCx_world",
    "ACCy_world",
    "ACCz_world",
]

BENDS = sorted(
    f"{c}_{s}" for c in FLEX for s in ("median", "iqr", "change")
)  # названия признаков
ALL = sorted(
    BENDS
    + [
        "gyro_rms",
        "gyro_p95",
        "acc_rms",
        "acc_p95",
        "rotation_deg",
        "rotation_step_p95_deg",
    ]
)

# какие признаки ждет моделька
FEATURES = {
    "logreg_21": ALL,
    "rf_21": ALL,
    "mlp_21": ALL,
    "cnn_1d": SENSORS,
}


def aggregate(x: Signal) -> pd.DataFrame:
    """Получаем таблицу из 21 признака"""
    # получаем трехмерный массив
    if x.ndim != 3 or x.shape[1:] != (WINDOW, len(SENSORS)) or not np.isfinite(x).all():
        raise ValueError("Ожидаем массив конечных чисел (N, 150, 21)")

    table = pd.DataFrame(index=range(len(x)))
    for i, col in enumerate(FLEX):
        values = x[:, :, i]

        # считаем признаки как из ноутбука eda
        table[f"{col}_median"] = np.median(values, axis=1)
        table[f"{col}_iqr"] = np.percentile(values, 75, axis=1) - np.percentile(
            values, 25, axis=1
        )
        table[f"{col}_change"] = np.median(np.abs(np.diff(values, axis=1)), axis=1)

    # признаки гироскопа и акселер-ра
    for name, indices in [("gyro", [9, 10, 11]), ("acc", [18, 19, 20])]:
        norm = np.linalg.norm(x[:, :, indices], axis=2)

        table[f"{name}_rms"] = np.sqrt(np.mean(norm**2, axis=1))
        table[f"{name}_p95"] = np.percentile(norm, 95, axis=1)

    # забрали кватернионы и отнормализовали
    q = x[:, :, [5, 6, 7, 8]].astype(np.float64)
    q /= np.maximum(np.linalg.norm(q, axis=2, keepdims=True), 1e-12)

    # изменения ориентации руки от начала до конца жеста
    end_dot = np.abs(np.sum(q[:, 0] * q[:, -1], axis=1)).clip(0, 1)
    step_dot = np.abs(np.sum(q[:, :-1] * q[:, 1:], axis=2)).clip(0, 1)

    # считаем скалярное произведение кватернионо
    table["rotation_deg"] = np.degrees(2 * np.arccos(end_dot))
    table["rotation_step_p95_deg"] = np.percentile(
        np.degrees(2 * np.arccos(step_dot)), 95, axis=1
    )

    return table[ALL]
