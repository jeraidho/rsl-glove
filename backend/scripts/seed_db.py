from pwdlib import PasswordHash
from pwdlib.hashers.argon2 import Argon2Hasher
from sqlalchemy import select

from app.config import settings
from app.db.models import Experiment, Metric, Model, User
from app.db.session import SessionFactory


def seed() -> None:
    with SessionFactory.begin() as session:
        if session.scalar(select(Model.id).limit(1)) is not None:
            return
        models = {
            "logreg_21": Model(
                name="logreg_21",
                version="v1",
                architecture="LogisticRegression",
                inference_enabled=True,
                weights_path="checkpoints/logreg_21.joblib",
            ),
            "rf_21": Model(
                name="rf_21",
                version="v1",
                architecture="RandomForestClassifier",
                inference_enabled=True,
                weights_path="checkpoints/rf_21.joblib",
            ),
            "mlp_21": Model(
                name="mlp_21",
                version="v1",
                architecture="GestureMLP",
                inference_enabled=True,
                weights_path="checkpoints/mlp_21.pt",
            ),
            "cnn_1d": Model(
                name="cnn_1d",
                version="v1",
                architecture="GestureCNN",
                inference_enabled=True,
                weights_path="checkpoints/cnn_1d.pt",
            ),
            "dummy_5": Model(
                name="dummy_5",
                version="v1",
                architecture="DummyClassifier",
                inference_enabled=False,
                weights_path=None,
            ),
            "logreg_15": Model(
                name="logreg_15",
                version="v1",
                architecture="LogisticRegression",
                inference_enabled=False,
                weights_path=None,
            ),
            "logreg_5": Model(
                name="logreg_5",
                version="v1",
                architecture="LogisticRegression",
                inference_enabled=False,
                weights_path=None,
            ),
            "rf_15": Model(
                name="rf_15",
                version="v1",
                architecture="RandomForestClassifier",
                inference_enabled=False,
                weights_path=None,
            ),
            "rf_5": Model(
                name="rf_5",
                version="v1",
                architecture="RandomForestClassifier",
                inference_enabled=False,
                weights_path=None,
            ),
        }
        session.add_all(models.values())
        session.flush()

        experiments: dict[str, Experiment] = {}

        for model_name, model in models.items():
            experiments[model_name] = Experiment(
                model_id=model.id,
                dataset_name="ASL-Sensor-Dataglove",
                dataset_version="asl",
                status="completed",
                config={
                    "splits": ["val", "test"],
                },
            )

        session.add_all(experiments.values())
        session.flush()

        metrics: list[tuple[str, str, str, float]] = [
            ("logreg_21", "accuracy", "val", 0.693),
            ("logreg_21", "macro_f1", "val", 0.689),
            ("logreg_21", "accuracy", "test", 0.722),
            ("logreg_21", "macro_f1", "test", 0.717),
            ("rf_21", "accuracy", "val", 0.612),
            ("rf_21", "macro_f1", "val", 0.603),
            ("rf_21", "accuracy", "test", 0.675),
            ("rf_21", "macro_f1", "test", 0.669),
            ("mlp_21", "accuracy", "val", 0.694),
            ("mlp_21", "macro_f1", "val", 0.688),
            ("mlp_21", "accuracy", "test", 0.698),
            ("mlp_21", "macro_f1", "test", 0.687),
            ("cnn_1d", "accuracy", "val", 0.78),
            ("cnn_1d", "macro_f1", "val", 0.765),
            ("cnn_1d", "accuracy", "test", 0.742),
            ("cnn_1d", "macro_f1", "test", 0.739),
            ("dummy_5", "accuracy", "val", 0.038),
            ("dummy_5", "accuracy", "test", 0.038),
            ("dummy_5", "macro_f1", "val", 0.003),
            ("dummy_5", "macro_f1", "test", 0.003),
            ("logreg_15", "accuracy", "val", 0.549),
            ("logreg_15", "accuracy", "test", 0.596),
            ("logreg_15", "macro_f1", "val", 0.545),
            ("logreg_15", "macro_f1", "test", 0.588),
            ("logreg_5", "accuracy", "val", 0.538),
            ("logreg_5", "accuracy", "test", 0.603),
            ("logreg_5", "macro_f1", "val", 0.532),
            ("logreg_5", "macro_f1", "test", 0.597),
            ("rf_15", "accuracy", "val", 0.461),
            ("rf_15", "accuracy", "test", 0.548),
            ("rf_15", "macro_f1", "val", 0.453),
            ("rf_15", "macro_f1", "test", 0.535),
            ("rf_5", "accuracy", "val", 0.452),
            ("rf_5", "accuracy", "test", 0.557),
            ("rf_5", "macro_f1", "val", 0.432),
            ("rf_5", "macro_f1", "test", 0.537),
        ]
        for model_name, metric_name, split, value in metrics:
            session.add(
                Metric(
                    experiment_id=experiments[model_name].id,
                    name=metric_name,
                    split=split,
                    epoch=None,
                    value=value,
                )
            )

        if settings.admin_password is None:
            raise ValueError("Insert ADMIN_PASSWORD in config.env")

        password_hasher = PasswordHash((Argon2Hasher(),))
        session.add(
            User(
                username=settings.admin_username,
                password_hash=password_hasher.hash(
                    settings.admin_password.get_secret_value()
                ),
                is_active=True,
            )
        )


if __name__ == "__main__":
    seed()
