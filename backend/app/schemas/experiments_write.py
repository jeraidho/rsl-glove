from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.schemas.experiments import EvaluationConfig
from app.schemas.models import Split


class ExperimentRunConfig(EvaluationConfig):
    model_config = ConfigDict(extra="forbid")

    splits: list[Split] = Field(min_length=1, max_length=3)

    @field_validator("splits")
    @classmethod
    def validate_unique_splits(cls, splits: list[Split]) -> list[Split]:
        if len(splits) != len(set(splits)):
            raise ValueError("Splits must be unique")
        return splits


class ExperimentCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_id: int = Field(gt=0)
    dataset_name: Literal["ASL-Sensor-Dataglove"]
    dataset_version: Literal["asl"]
    config: ExperimentRunConfig
