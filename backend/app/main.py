from fastapi import FastAPI

from app.api import auth, experiments_read, experiments_write, forward, models, system

app = FastAPI(
    title="Sign Language Physical Recognition Research API",
    description="Сервис для оценки модели распознавания жестового языка с датчиков",
    version="0.1.0",
    swagger_ui_parameters={
        "defaultModelsExpandDepth": -1,  # скрыла
    },
)

app.include_router(system.router)
app.include_router(auth.router)
app.include_router(experiments_read.router)
app.include_router(experiments_write.router)
app.include_router(forward.router)
app.include_router(models.router)
