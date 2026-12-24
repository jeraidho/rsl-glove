from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, JsonValue

from app.schemas.models import Score
from app.services.features import SENSORS, WINDOW

Reading = Annotated[
    float,
    Field(strict=True, allow_inf_nan=False, ge=-1e15, le=1e15),
]

# строго 21 элемент
Frame = Annotated[list[Reading], Field(min_length=21, max_length=21)]

EXAMPLE_FRAME: list[JsonValue] = [1 if i == 5 else 0 for i in range(21)]


class ForwardRequest(BaseModel):
    model_config = ConfigDict(
        extra="forbid",  # не передаем лишние ключи
        json_schema_extra={
            "examples": [
                {
                    "model_id": 4,
                    "samples": [EXAMPLE_FRAME for _ in range(WINDOW)],  # пример запроса
                }
            ]
        },
    )

    model_id: int = Field(
        strict=True, gt=0
    )  # айдишка больше нуля + без приведения типов
    samples: list[Frame] = Field(
        min_length=WINDOW,
        max_length=WINDOW,
        description="Каналы по порядку: "
        + ", ".join(SENSORS),  # подсказка с точным порядком датчиков
    )  # проверка что список из 150 кадров


# схема результата инференса модельки
class Prediction(BaseModel):
    model_id: int
    label: str = Field(pattern="^[a-z]$")  # ровно одна латинская буква – ответ
    class_index: int = Field(ge=0, lt=26)  # индекс класса
    confidence: Score  # уверенность модельки
