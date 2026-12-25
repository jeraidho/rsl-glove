from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

# строгая типизация значений
Split = Literal["train", "val", "test"]
MetricName = Literal["accuracy", "macro_f1"]
Score = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]


class ErrorResponse(BaseModel):
    detail: str


# для клиента
class ModelInfo(BaseModel):
    model_config = ConfigDict(
        from_attributes=True
    )  # читаем атрибуты и создаем объект схемы

    id: int
    name: str
    version: str
    architecture: str
    inference_enabled: bool


# для нас
class ModelRecord(ModelInfo):
    weights_path: str | None


class Comparison(BaseModel):
    model: ModelInfo
    metric: MetricName
    split: Split
    dataset_name: str
    dataset_version: str
    experiment_count: int
    mean: Score
    best: Score
    best_experiment_id: int
