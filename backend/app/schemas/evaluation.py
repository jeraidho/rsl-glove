from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue

from app.schemas.models import MetricName, Score, Split


# на какой выборке тестим модель
class Selection(BaseModel):
    model_config = ConfigDict(extra="forbid")  # не принимаем доп поля
    version: Literal["asl"] = "asl"
    split: Split = "test"


class Evaluation(Selection):  # результат оценки модели
    n_samples: int = Field(gt=0)
    accuracy: Score
    macro_f1: Score


class MetricRow(BaseModel):
    name: MetricName
    split: Split
    epoch: None = None
    value: Score


class ExperimentSeed(BaseModel):  # структура для экспа
    model_name: str
    model_version: str
    dataset_name: str
    dataset_version: str
    status: str
    config: dict[str, JsonValue]
    metrics: list[MetricRow]
