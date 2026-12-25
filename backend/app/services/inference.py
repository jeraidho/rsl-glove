import logging
from pathlib import Path
from threading import Lock
from typing import Any

import joblib
import numpy as np
import torch
from numpy.typing import NDArray
from sklearn import __version__ as sklearn_version
from sklearn.preprocessing import StandardScaler

from app.schemas.forward import ForwardRequest, Prediction
from app.schemas.models import ModelRecord
from app.services.features import FEATURES, LABELS, SENSORS, Signal, aggregate
from app.services.networks import GestureCNN, GestureMLP

BACKEND = Path(__file__).resolve().parents[2]
LOGGER = logging.getLogger(__name__)

NETS = {
    "mlp_21": GestureMLP,
    "cnn_1d": GestureCNN,
}


class Unavailable(Exception):
    """Модель отсутствует, повреждена или несовместима."""


# единый класс для предсказаний всех моделей
class Predictor:
    def __init__(
        self,
        name: str,
        estimator: Any,
        scaler: StandardScaler | None = None,
    ) -> None:
        self.name = name
        self.estimator = estimator
        self.scaler = scaler

    def probabilities(self, x: Signal) -> NDArray[np.float64]:
        if self.name not in NETS:  # для классика
            frame = aggregate(x)[FEATURES[self.name]]
            probabilities = self.estimator.predict_proba(frame)
        else:  # для нейронок
            if self.scaler is None:
                raise ValueError("Нет параметров нормировки")

            # нормируем
            if self.name == "cnn_1d":
                flat = self.scaler.transform(x.reshape(-1, 21))
                data = flat.reshape(x.shape).transpose(0, 2, 1)
            else:
                data = self.scaler.transform(aggregate(x))

            data = np.ascontiguousarray(np.clip(data, -8, 8), dtype=np.float32)

            # получаем вероятности
            with torch.inference_mode():
                logits = self.estimator(torch.from_numpy(data))
                probabilities = torch.softmax(logits, dim=1).cpu().numpy()

        result = np.asarray(probabilities, dtype=np.float64)

        if (
            result.shape != (len(x), 26)
            or not np.isfinite(result).all()
            or (result < 0).any()
            or (result > 1).any()
            or not np.allclose(result.sum(axis=1), 1)
        ):
            raise ValueError("Неверный выход модели")
        return result


def load_artifact(path: Path, name: str) -> Predictor:
    is_net = name in NETS

    bundle = (
        torch.load(path, map_location="cpu", weights_only=True)
        if is_net
        else joblib.load(path)
    )

    if (
        bundle["name"] != name
        or bundle["version"] != "v1"
        or bundle["labels"] != LABELS
        or bundle["columns"] != FEATURES[name]
        or bundle["sensors"] != SENSORS
    ):
        raise ValueError("Несовместимый формат артефакта")

    if not is_net:
        estimator = bundle["estimator"]

        if bundle["sklearn"] != sklearn_version or list(estimator.classes_) != list(
            range(26)
        ):
            raise ValueError("Проверьте версию scikit-learn и порядок классов")

        if name.startswith("rf_"):
            estimator.n_jobs = 1

        return Predictor(name, estimator)

    net = NETS[name]()
    net.load_state_dict(bundle["state_dict"], strict=True)
    net.eval()

    scaler = StandardScaler()
    scaler.mean_ = np.array(bundle["mean"], dtype=np.float64)
    scaler.scale_ = np.array(bundle["scale"], dtype=np.float64)
    scaler.n_features_in_ = 21

    if name == "mlp_21":
        scaler.feature_names_in_ = np.array(FEATURES[name], dtype=object)

    if (
        scaler.scale_.shape != (21,)
        or scaler.mean_.shape != (21,)
        or not np.isfinite(scaler.mean_).all()
        or not np.isfinite(scaler.scale_).all()
        or (scaler.scale_ <= 0).any()
    ):
        raise ValueError("Проверьте параметры StandardScaler")

    return Predictor(name, net, scaler)


class ModelStore:
    """Кэш загруженных моделей."""

    def __init__(self, root: Path = BACKEND) -> None:
        self.root = root.resolve()
        self._cache: dict[Path, tuple[int, int, Predictor]] = {}
        self._lock = Lock()

    def clear(self) -> None:
        with self._lock:
            self._cache.clear()

    def get(self, row: ModelRecord) -> Predictor:
        if not row.inference_enabled:
            raise PermissionError("Инференс отключён")

        suffix = "pt" if row.name in NETS else "joblib"
        expected = f"checkpoints/{row.name}.{suffix}"

        if (
            row.name not in FEATURES
            or row.version != "v1"
            or row.weights_path != expected
        ):
            raise Unavailable

        try:
            path = (self.root / expected).resolve(strict=True)

            if path != self.root / expected:
                raise Unavailable

            with self._lock:
                info = path.stat()
                key = (info.st_mtime_ns, info.st_size)
                cached = self._cache.get(path)

                if cached is None or cached[:2] != key:
                    cached = (*key, load_artifact(path, row.name))
                    self._cache[path] = cached

                return cached[2]

        except Exception as exc:
            LOGGER.exception("Ошибка загрузки модели id=%s", row.id)
            raise Unavailable from exc


def predict(
    store: ModelStore,
    row: ModelRecord,
    request: ForwardRequest,
) -> Prediction:
    model = store.get(row)

    try:
        x = np.asarray([request.samples], dtype=np.float32)
        scores = model.probabilities(x)[0]
        idx = int(scores.argmax())

        return Prediction(
            model_id=row.id,
            label=LABELS[idx],
            class_index=idx,
            confidence=float(scores[idx]),
        )

    except Exception as exc:
        LOGGER.exception("Ошибка вычисления для модели id=%s", row.id)
        raise Unavailable from exc
