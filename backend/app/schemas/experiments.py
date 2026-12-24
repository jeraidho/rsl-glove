from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict


class EvaluationConfig(BaseModel):
    splits: list[Literal["train", "val", "test"]]


class ExperimentResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    model_id: int
    dataset_name: str
    dataset_version: str
    status: str
    config: EvaluationConfig
    created_at: datetime


class ExperimentListResponse(BaseModel):
    items: list[ExperimentResponse]
    total: int
    limit: int
    offset: int


class MetricResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    experiment_id: int
    name: str
    split: Literal["train", "val", "test"]
    epoch: int | None
    value: float
