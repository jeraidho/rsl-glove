from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from app.db.models import Base, Experiment, Metric, Model
from app.schemas.evaluation import Selection
from app.schemas.forward import ForwardRequest
from app.schemas.models import ModelRecord
from app.services.evaluation import evaluate_model
from app.services.inference import BACKEND, ModelStore


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    monkeypatch.setenv("DATABASE_URL", "sqlite://")
    monkeypatch.setenv("JWT_SECRET_KEY", "test-only-secret-key-at-least-32-bytes")

    from app.api import forward, models
    from app.db.session import get_db

    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)

    with Session(engine) as db:
        for i, name in enumerate(
            ["logreg_21", "rf_21", "mlp_21", "cnn_1d", "dummy_5"], 1
        ):
            suffix = "pt" if i in (3, 4) else "joblib"
            db.add(
                Model(
                    id=i,
                    name=name,
                    version="v1",
                    architecture=name,
                    inference_enabled=i != 5,
                    weights_path=f"checkpoints/{name}.{suffix}" if i != 5 else None,
                )
            )
        db.flush()
        for i, score in [(1, 0.717), (4, 0.739)]:
            db.add(
                Experiment(
                    id=i,
                    model_id=i,
                    dataset_name="ASL-Sensor-Dataglove",
                    dataset_version="asl",
                    status="completed",
                    config={},
                )
            )
            db.flush()
            db.add(
                Metric(
                    experiment_id=i,
                    name="macro_f1",
                    split="test",
                    epoch=None,
                    value=score,
                )
            )
        db.commit()

    def test_db() -> Iterator[Session]:
        with Session(engine) as db:
            yield db

    app = FastAPI()
    app.include_router(models.router)
    app.include_router(forward.router)
    app.dependency_overrides[get_db] = test_db

    try:
        with TestClient(app) as test_client:
            yield test_client
    finally:
        engine.dispose()


@pytest.fixture
def body() -> ForwardRequest:
    path = BACKEND / "data" / "asl" / "forward.json"
    return ForwardRequest.model_validate_json(path.read_bytes())


def test_models(client: TestClient) -> None:
    response = client.get("/models")
    assert response.status_code == 200
    assert len(response.json()) == 5
    assert all("weights_path" not in row for row in response.json())

    response = client.get("/models/1")
    assert response.status_code == 200
    assert "weights_path" not in response.json()
    assert client.get("/models/999").status_code == 404


def test_comparison(client: TestClient) -> None:
    response = client.get("/models/compare")
    assert response.status_code == 200
    assert [row["model"]["id"] for row in response.json()] == [4, 1]


@pytest.mark.parametrize("model_id", [1, 2, 3, 4])
def test_forward(client: TestClient, body: ForwardRequest, model_id: int) -> None:
    request = body.model_copy(update={"model_id": model_id})
    response = client.post("/forward", json=request.model_dump())
    assert response.status_code == 200
    result = response.json()
    assert result["model_id"] == model_id
    assert result["label"] == "a"
    assert 0 <= result["confidence"] <= 1


@pytest.mark.parametrize("model_id, status", [(5, 403), (999, 404)])
def test_forward_errors(
    client: TestClient, body: ForwardRequest, model_id: int, status: int
) -> None:
    request = body.model_copy(update={"model_id": model_id})
    assert client.post("/forward", json=request.model_dump()).status_code == status


def test_invalid_signal(client: TestClient, body: ForwardRequest) -> None:
    request = body.model_copy(update={"samples": body.samples[:149]})
    assert client.post("/forward", json=request.model_dump()).status_code == 422


def test_evaluation(body: ForwardRequest, tmp_path: Path) -> None:
    data_dir = tmp_path / "asl"
    data_dir.mkdir()
    x = np.asarray([body.samples], dtype=np.float32)
    np.savez(data_dir / "test.npz", x=x, y=np.array([0]))

    row = ModelRecord(
        id=4,
        name="cnn_1d",
        version="v1",
        architecture="GestureCNN",
        inference_enabled=True,
        weights_path="checkpoints/cnn_1d.pt",
    )
    result = evaluate_model(ModelStore().get(row), Selection(), data_dir=tmp_path)
    assert result.n_samples == 1
    assert result.accuracy == 1.0
    assert result.macro_f1 == 1.0
