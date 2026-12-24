from typing import Literal

from pydantic import BaseModel


class HealthResponse(BaseModel):
    status: Literal["ok"]


class InfoResponse(BaseModel):
    name: str
    version: str
    description: str
