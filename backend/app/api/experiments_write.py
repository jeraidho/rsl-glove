from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Response
from sqlalchemy.orm import Session

from app.db.ml_repository import MLRepository
from app.db.session import get_db
from app.schemas.experiments import ExperimentResponse
from app.schemas.experiments_write import ExperimentCreate
from app.services.auth import get_current_user
from app.services.experiments_write import (
    create_experiment,
    delete_experiment,
)
from app.services.inference import Unavailable

router = APIRouter(
    prefix="/experiments",
    tags=["experiments(auth)"],
    dependencies=[Depends(get_current_user)],
)


@router.post(
    "",
    status_code=201,
    responses={
        401: {"description": "Требуется действительный JWT"},
        403: {"description": "Инференс отключён или пользователь неактивен"},
        404: {"description": "Модель не найдена"},
        503: {"description": "Веса модели или данные оценки недоступны"},
    },
)
def create(
    data: ExperimentCreate,
    db: Annotated[Session, Depends(get_db)],
) -> ExperimentResponse:
    model = MLRepository(db).model(data.model_id)
    if model is None:
        raise HTTPException(status_code=404, detail="Model not found")

    if not model.inference_enabled:
        raise HTTPException(status_code=403, detail="Model inference is disabled")

    try:
        experiment = create_experiment(db, data, model)
    except (Unavailable, FileNotFoundError) as exc:
        raise HTTPException(
            status_code=503,
            detail="Model weights or evaluation data are unavailable",
        ) from exc

    return ExperimentResponse.model_validate(experiment)


@router.delete("/{id}", status_code=204)
def delete(
    id: int,
    db: Annotated[Session, Depends(get_db)],
) -> Response:
    if not delete_experiment(db, id):
        raise HTTPException(
            status_code=404,
            detail="Experiment not found",
        )

    return Response(status_code=204)
