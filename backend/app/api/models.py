from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Path, Query
from sqlalchemy.orm import Session

from app.db.ml_repository import MLRepository
from app.db.session import get_db
from app.schemas.models import Comparison, ErrorResponse, MetricName, ModelInfo, Split
from app.services.comparison import compare

router = APIRouter(tags=["models"])


@router.get(
    "/models", summary="Все модели, включая отключённые"
)  # возвращает список всех моделей без путей к весам
def models(
    db: Annotated[Session, Depends(get_db)],
) -> list[ModelInfo]:
    return MLRepository(db).models()


# сравниваем результаты экспериментов
@router.get(
    "/models/compare",
    summary="Сравнить итоговые метрики завершённых экспериментов",
)
def compare_models(
    db: Annotated[Session, Depends(get_db)],
    metric: MetricName = "macro_f1",
    split: Split = "test",
    dataset_name: Annotated[str, Query(min_length=1)] = "ASL-Sensor-Dataglove",
    dataset_version: Annotated[str, Query(min_length=1)] = "asl",
    model_ids: Annotated[
        list[Annotated[int, Query(gt=0)]] | None,
        Query(description="Повторите model_ids для каждой модели"),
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


# возвращаем информацию о конкретной модели или ошибку 404
@router.get(
    "/models/{id}",
    summary="Получить карточку модели",
    responses={
        404: {
            "model": ErrorResponse,
            "description": "Модель не найдена",
        }
    },
)
def model_info(
    id: Annotated[int, Path(gt=0)],
    db: Annotated[Session, Depends(get_db)],
) -> ModelInfo:
    row = MLRepository(db).model(id)

    if row is None:
        raise HTTPException(404, "Модель не найдена")

    return ModelInfo.model_validate(row.model_dump(exclude={"weights_path"}))
