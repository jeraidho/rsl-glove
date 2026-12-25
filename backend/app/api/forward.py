from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.db.ml_repository import MLRepository
from app.db.session import get_db
from app.schemas.forward import ForwardRequest, Prediction
from app.schemas.models import ErrorResponse
from app.services.inference import ModelStore, Unavailable, predict

router = APIRouter(tags=["forward"])
store = ModelStore()


@router.post(
    "/forward",
    summary="Распознать одну букву ASL по сигналу перчатки",
    responses={
        404: {"model": ErrorResponse, "description": "Модель не найдена"},
        403: {"model": ErrorResponse, "description": "Инференс отключён"},
        503: {"model": ErrorResponse, "description": "Модель недоступна"},
    },
)
def forward(
    request: ForwardRequest,
    db: Annotated[Session, Depends(get_db)],
) -> Prediction:
    row = MLRepository(db).model(request.model_id)

    if row is None:
        raise HTTPException(404, "Модель не найдена")

    if not row.inference_enabled:
        raise HTTPException(403, "Инференс для этой модели отключён")

    try:
        return predict(store, row, request)

    except Unavailable as exc:
        raise HTTPException(503, "Модель временно недоступна") from exc
