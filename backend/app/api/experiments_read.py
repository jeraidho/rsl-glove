from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.db.models import Experiment, Metric
from app.db.session import get_db
from app.schemas.experiments import (
    ExperimentListResponse,
    ExperimentResponse,
    MetricResponse,
)

router = APIRouter(tags=["experiments(read-only)"])


@router.get(
    "/experiments",
    response_model=ExperimentListResponse,
    summary="Получить все эксперименты в БД",
    tags=["experiments(read-only)"],
)
def get_experiments(
    db: Annotated[Session, Depends(get_db)],
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
) -> dict[str, int | list[ExperimentResponse]]:
    experiments_select = (
        select(Experiment).order_by(Experiment.id).offset(offset).limit(limit)
    )
    experiments = db.scalars(experiments_select)
    experiments_validated = [
        ExperimentResponse.model_validate(experiment) for experiment in experiments
    ]
    return {
        "items": experiments_validated,
        "total": db.scalar(select(func.count(Experiment.id))) or 0,
        "offset": offset,
        "limit": limit,
    }


@router.get(
    "/experiments/{experiment_id}",
    response_model=ExperimentResponse,
    summary="Получить эксперимент по id",
    tags=["experiments(read-only)"],
    responses={404: {"description": "Эксперимент не найден"}},
)
def get_experiment(
    db: Annotated[Session, Depends(get_db)], experiment_id: int
) -> Experiment:
    experiment = db.get(Experiment, experiment_id)

    if experiment is None:
        raise HTTPException(status_code=404, detail="Эксперимент не найден")

    return experiment


@router.get(
    "/experiments/{experiment_id}/metrics",
    response_model=list[MetricResponse],
    summary="Получить все метрики по id эксперимента",
    tags=["experiments(read-only)"],
    responses={404: {"description": "Эксперимент не найден"}},
)
def get_experiment_metrics(
    db: Annotated[Session, Depends(get_db)], experiment_id: int
) -> list[Metric]:
    if db.get(Experiment, experiment_id) is None:
        raise HTTPException(status_code=404, detail="Эксперимент не найден")

    all_metrics = (
        select(Metric).where(Metric.experiment_id == experiment_id).order_by(Metric.id)
    )

    return list(db.scalars(all_metrics))
