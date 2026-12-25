from sqlalchemy.orm import Session

from app.db.models import Experiment, Metric
from app.schemas.evaluation import Selection
from app.schemas.experiments_write import ExperimentCreate
from app.schemas.models import ModelRecord
from app.services.evaluation import evaluate_model
from app.services.inference import ModelStore

model_store = ModelStore()


def create_experiment(
    db: Session,
    data: ExperimentCreate,
    model: ModelRecord,
) -> Experiment:
    experiment = Experiment(
        model_id=model.id,
        dataset_name=data.dataset_name,
        dataset_version=data.dataset_version,
        config=data.config.model_dump(),
        status="running",
    )
    db.add(experiment)
    db.commit()

    try:
        predictor = model_store.get(model)
        metrics: list[Metric] = []

        for split in data.config.splits:
            result = evaluate_model(
                predictor,
                Selection(version=data.dataset_version, split=split),
            )
            metrics.extend(
                [
                    Metric(
                        experiment_id=experiment.id,
                        name="accuracy",
                        split=split,
                        epoch=None,
                        value=result.accuracy,
                    ),
                    Metric(
                        experiment_id=experiment.id,
                        name="macro_f1",
                        split=split,
                        epoch=None,
                        value=result.macro_f1,
                    ),
                ]
            )

        db.add_all(metrics)
        experiment.status = "completed"
        db.commit()
    except Exception:
        db.rollback()
        experiment.status = "failed"
        db.commit()
        raise

    return experiment


def delete_experiment(db: Session, experiment_id: int) -> bool:
    experiment = db.get(Experiment, experiment_id)

    if experiment is None:
        return False

    db.delete(experiment)
    db.commit()

    return True
