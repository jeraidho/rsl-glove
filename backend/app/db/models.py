from datetime import datetime
from typing import Any

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    String,
    UniqueConstraint,
    func,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column
from sqlalchemy.types import JSON


class Base(DeclarativeBase):
    pass


class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(primary_key=True)
    username: Mapped[str] = mapped_column(String(100), unique=True)
    password_hash: Mapped[str] = mapped_column(String(255))
    is_active: Mapped[bool] = mapped_column(default=True)


class Model(Base):
    __tablename__ = "models"
    __table_args__ = {
        CheckConstraint(
            "NOT inference_enabled OR weights_path is NOT NULL",
            name="ck_models_weights",
        ),
        UniqueConstraint("name", "version", name="uk_model_version"),
    }

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(50), unique=True)
    version: Mapped[str] = mapped_column(String(20))
    architecture: Mapped[str] = mapped_column(String(50))
    inference_enabled: Mapped[bool] = mapped_column(default=False)
    weights_path: Mapped[str | None] = mapped_column(String(255), nullable=True)


class Experiment(Base):
    __tablename__ = "experiments"

    id: Mapped[int] = mapped_column(primary_key=True)
    model_id: Mapped[int] = mapped_column(ForeignKey(Model.id))
    dataset_name: Mapped[str] = mapped_column(String(50))
    dataset_version: Mapped[str] = mapped_column(String(20))
    status: Mapped[str] = mapped_column(String(20))
    config: Mapped[dict[str, Any]] = mapped_column(type_=JSON)
    datetime: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )


class Metric(Base):
    __tablename__ = "metrics"

    id: Mapped[int] = mapped_column(primary_key=True)
    experiment_id: Mapped[int] = mapped_column(
        ForeignKey(Experiment.id, ondelete="CASCADE")
    )
    name: Mapped[str] = mapped_column(String(50))
    split: Mapped[str] = mapped_column(String(50))
    epoch: Mapped[int | None] = mapped_column(nullable=True)
    value: Mapped[float] = mapped_column(Float)
