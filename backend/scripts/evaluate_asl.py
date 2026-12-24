import argparse

from app.db.ml_repository import MLRepository
from app.db.session import SessionFactory
from app.schemas.evaluation import Selection
from app.services.evaluation import evaluate_model
from app.services.features import FEATURES
from app.services.inference import ModelStore


def main() -> None:
    # теперь можем запускать через флаги из терминала
    parser = argparse.ArgumentParser(description="Оценка обученных моделей ASL")
    parser.add_argument("--model", choices=sorted(FEATURES))
    parser.add_argument("--split", choices=["train", "val", "test"], default="test")
    args = parser.parse_args()

    store = ModelStore()  # кэш весов
    selection = Selection(split=args.split)  # схема выборки

    with SessionFactory() as db:
        repo = MLRepository(db)

        models = [
            info
            for info in repo.models()
            if info.inference_enabled
            and (args.model is None or info.name == args.model)
        ]

        if not models:
            parser.error("Нет доступных моделей для оценки")

        for info in models:
            row = repo.model(info.id)  # вся инфа о модели

            if row is None:
                raise RuntimeError("Модель не найдена")

            result = evaluate_model(store.get(row), selection)  # прогоняем модельку
            print(info.name, result.model_dump_json())


if __name__ == "__main__":
    main()
