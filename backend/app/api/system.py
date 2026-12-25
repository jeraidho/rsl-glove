from fastapi import APIRouter

from app.schemas.system import HealthResponse, InfoResponse

router = APIRouter(tags=["system"])


@router.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="ok")


@router.get("/info", response_model=InfoResponse)
def info() -> InfoResponse:
    return InfoResponse(
        name="Распознавание жестового языка по данным сенсорной перчатки (Research-трек)",
        version="0.1.0",
        description=(
            "Сервис для инференса и исследования разных моделей, обученных для распознавания потока данных"
            " из датчика для распознавания дактилирования (отдельных символов) для жестового языка"
        ),
    )
