from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import Experiment, Metric, Model
from app.schemas.models import MetricName, ModelInfo, ModelRecord, Split


class MLRepository:
    def __init__(self, db: Session) -> None:
        self.db = db

    def models(self) -> list[ModelInfo]:  # получили все модели
        return [
            ModelInfo.model_validate(m)
            for m in self.db.scalars(select(Model).order_by(Model.id))
        ]

    def model(
        self, model_id: int
    ) -> ModelRecord | None:  # получили одну модельку по ключу
        row = self.db.get(Model, model_id)
        return ModelRecord.model_validate(row) if row else None

    def results(
        self,
        metric: MetricName,
        split: Split,
        dataset_name: str,
        dataset_version: str,
        ids: list[int] | None,
    ) -> list[tuple[ModelInfo, int, float]]:
        query = (
            select(Model, Experiment.id, Metric.value)
            .join(Experiment, Experiment.model_id == Model.id)
            .join(Metric, Metric.experiment_id == Experiment.id)
            .where(
                Experiment.status == "completed",  # только завершенные эксперименты
                Experiment.dataset_name
                == dataset_name,  # ниже проверки одинакоых параметров
                Experiment.dataset_version == dataset_version,
                Metric.name == metric,
                Metric.split == split,
                Metric.epoch.is_(None),
            )
            .order_by(Model.id, Experiment.id, Metric.id)
        )

        if ids:
            query = query.where(Model.id.in_(ids))

        return [
            (ModelInfo.model_validate(m), eid, value)
            for m, eid, value in self.db.execute(query)
        ]
