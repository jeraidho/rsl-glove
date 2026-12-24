from pydantic import BaseModel
from typing import Literal


class HealthResponse(BaseModel):
    status: Literal["ok"]


class InfoResponse(BaseModel):
    name: str
    version: str
    description: str
