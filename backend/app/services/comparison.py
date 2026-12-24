from statistics import fmean

from app.db.ml_repository import MLRepository
from app.schemas.models import Comparison, MetricName, ModelInfo, Split


def compare(
    repo: MLRepository,
    metric: MetricName,
    split: Split,
    dataset_name: str,
    dataset_version: str,
    model_ids: list[int] | None,
) -> list[Comparison]:
    # группируем результаты по моделям и экспам
    models: dict[int, ModelInfo] = {}
    scores: dict[int, dict[int, float]] = {}

    for m, experiment_id, value in repo.results(
        metric, split, dataset_name, dataset_version, model_ids
    ):
        models[m.id] = m
        scores.setdefault(m.id, {})[experiment_id] = value

    rows = []

    for mid, by_experiment in scores.items():
        best_id, best = max(
            by_experiment.items(),
            key=lambda item: item[1],
        )  # считаем статистику

        rows.append(
            Comparison(
                model=models[mid],
                metric=metric,
                split=split,
                dataset_name=dataset_name,
                dataset_version=dataset_version,
                experiment_count=len(by_experiment),
                mean=fmean(by_experiment.values()),
                best=best,
                best_experiment_id=best_id,
            )
        )

    return sorted(
        rows, key=lambda item: (-item.mean, item.model.id)
    )  # сортируем по убыванию средней метрики
