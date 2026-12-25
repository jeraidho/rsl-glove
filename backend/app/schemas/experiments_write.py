from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field, JsonValue


class ExperimentCreate(BaseModel):
    model_id: int = Field(gt=0)
    dataset_name: str = Field(min_length=1, max_length=50)
    dataset_version: str = Field(min_length=1, max_length=20)
    config: dict[str, JsonValue]


class ExperimentResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    model_id: int
    dataset_name: str
    dataset_version: str
    status: str
    config: dict[str, JsonValue]
    created_at: datetime
