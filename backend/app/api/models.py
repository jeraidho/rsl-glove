from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Path, Query
from sqlalchemy.orm import Session

from app.db.ml_repository import MLRepository
from app.db.session import get_db
from app.schemas.models import Comparison, ErrorResponse, MetricName, ModelInfo, Split
from app.services.comparison import compare

router = APIRouter(tags=["models"])


@router.get("/models", summary="Получить все сохраненные модели")
def models(
    db: Annotated[Session, Depends(get_db)],
) -> list[ModelInfo]:
    return MLRepository(db).models()


@router.get("/models/compare", summary="Сравнить модели по метрикам")
def compare_models(
    db: Annotated[Session, Depends(get_db)],
    metric: MetricName = "macro_f1",
    split: Split = "test",
    dataset_name: Annotated[str, Query(min_length=1)] = "ASL-Sensor-Dataglove",
    dataset_version: Annotated[str, Query(min_length=1)] = "asl",
    model_ids: Annotated[
        list[Annotated[int, Query(gt=0)]] | None,
        Query(),
    ] = None,
) -> list[Comparison]:
    return compare(
        MLRepository(db),
        metric,
        split,
        dataset_name,
        dataset_version,
        model_ids,
    )


@router.get(
    "/models/{id}",
    responses={404: {"model": ErrorResponse}},
    summary="Получить информацию о модели по id",
)
def model_info(
    id: Annotated[int, Path(gt=0)],
    db: Annotated[Session, Depends(get_db)],
) -> ModelInfo:
    row = MLRepository(db).model(id)

    if row is None:
        raise HTTPException(404, "Модель не найдена")

    return ModelInfo.model_validate(row.model_dump(exclude={"weights_path"}))
