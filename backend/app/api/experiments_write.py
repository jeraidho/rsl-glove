from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Response
from sqlalchemy.orm import Session

from app.db.session import get_db
from app.schemas.experiments_write import (
    ExperimentCreate,
    ExperimentResponse,
)
from app.services.auth import get_current_user
from app.services.experiments_write import (
    create_experiment,
    delete_experiment,
)

router = APIRouter(
    prefix="/experiments",
    tags=["experiments(auth)"],
    dependencies=[Depends(get_current_user)],
)


@router.post("", status_code=201)
def create(
    data: ExperimentCreate,
    db: Annotated[Session, Depends(get_db)],
) -> ExperimentResponse:
    experiment = create_experiment(db, data)

    if experiment is None:
        raise HTTPException(status_code=404, detail="Model not found")

    return ExperimentResponse.model_validate(experiment)


@router.delete("/{id}", status_code=204)
def delete(
    id: int,
    db: Annotated[Session, Depends(get_db)],
) -> Response:
    if not delete_experiment(db, id):
        raise HTTPException(
            status_code=404,
            detail="Experiment not found",
        )

    return Response(status_code=204)
