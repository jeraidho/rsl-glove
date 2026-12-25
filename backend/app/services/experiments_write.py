from sqlalchemy.orm import Session

from app.db.models import Experiment, Model
from app.schemas.experiments_write import ExperimentCreate


def create_experiment(db: Session, data: ExperimentCreate) -> Experiment | None:
    if db.get(Model, data.model_id) is None:
        return None

    experiment = Experiment(
        model_id=data.model_id,
        dataset_name=data.dataset_name,
        dataset_version=data.dataset_version,
        config=data.config,
        status="pending",
    )

    db.add(experiment)
    db.commit()
    db.refresh(experiment)

    return experiment


def delete_experiment(db: Session, experiment_id: int) -> bool:
    experiment = db.get(Experiment, experiment_id)

    if experiment is None:
        return False

    db.delete(experiment)
    db.commit()

    return True
