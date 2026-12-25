from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from app.db.models import Base, Model, User

EXPERIMENT = {
    "model_id": 1,
    "dataset_name": "ASL-Sensor-Dataglove",
    "dataset_version": "asl",
    "config": {"splits": ["test"]},
}


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    monkeypatch.setenv("DATABASE_URL", "sqlite://")
    monkeypatch.setenv("JWT_SECRET_KEY", "test-only-secret-key-at-least-32-bytes")

    from app.db.session import get_db
    from app.main import app
    from app.services.auth import password_hash

    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)

    with Session(engine) as db:
        db.add_all(
            [
                User(
                    username="tester",
                    password_hash=password_hash.hash("test-password"),
                    is_active=True,
                ),
                Model(
                    id=1,
                    name="logreg_21",
                    version="v1",
                    architecture="LogisticRegression",
                    inference_enabled=True,
                    weights_path="checkpoints/logreg_21.joblib",
                ),
            ]
        )
        db.commit()

    def test_db() -> Iterator[Session]:
        with Session(engine) as db:
            yield db

    app.dependency_overrides[get_db] = test_db
    try:
        with TestClient(app) as test_client:
            yield test_client
    finally:
        app.dependency_overrides.pop(get_db)
        engine.dispose()


def test_info(client: TestClient) -> None:
    response = client.get("/info")

    assert response.status_code == 200
    assert response.json()["name"]


def test_invalid_limit(client: TestClient) -> None:
    response = client.get("/experiments", params={"limit": 0})

    assert response.status_code == 422


def test_create_experiment_requires_token(client: TestClient) -> None:
    response = client.post("/experiments", json=EXPERIMENT)

    assert response.status_code == 401


def test_run_experiment(client: TestClient) -> None:
    login = client.post(
        "/auth/token",
        data={"username": "tester", "password": "test-password"},
    )
    assert login.status_code == 200
    token = login.json()["access_token"]

    response = client.post(
        "/experiments",
        json=EXPERIMENT,
        headers={"Authorization": f"Bearer {token}"},
    )
    assert response.status_code == 201
    experiment = response.json()
    assert experiment["status"] == "completed"

    response = client.get(f"/experiments/{experiment['id']}/metrics")
    assert response.status_code == 200
    metrics = response.json()
    assert len(metrics) == 2
    assert {metric["name"] for metric in metrics} == {"accuracy", "macro_f1"}
    assert all(metric["split"] == "test" for metric in metrics)
    assert all(metric["epoch"] is None for metric in metrics)