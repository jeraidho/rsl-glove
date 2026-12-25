# Сервис на FastAPI

Сервис распознаёт буквы ASL по данным сенсорной перчатки и позволяет сравнивать предобученные модели.

## Создание БД (SQLite) и заполнение данными

Все команды в этом разделе выполняются из директории `backend`.

1. Установить зависимости:

   ```bash
   uv sync --locked
   ```

2. При первом запуске создать локальный файл настроек:

   ```bash
   cp .env.example config.env
   ```

   В `config.env` укажите `ADMIN_USERNAME`, задайте `ADMIN_PASSWORD` и
   `JWT_SECRET_KEY`. Случайный ключ можно сгенерировать командой
   `openssl rand -hex 32`. Не добавляйте `config.env` в Git.

3. Создать таблицы через Alembic и заполнить их с помощью `scripts.seed_db`:

   ```bash
   uv run alembic upgrade head
   uv run python -m scripts.seed_db
   ```

## Запуск сервиса

После подготовки БД запустите сервер из директории `backend`:

```bash
uv run uvicorn app.main:app --reload
```

Для запуска через Docker подготовьте `config.env` по шагу 2 и выполните из `backend`:

```bash
docker compose --env-file congig.env up -d
```

Docker Compose применит миграции и заполнит БД при старте.
Документация API доступна в [Swagger UI](http://127.0.0.1:8000/docs).

## Пример эксперимента

`POST /experiments` оценивает предобученную модель на выбранных выборках
(`train`, `val`, `test`) и сохраняет метрики `accuracy` и `macro_f1`.
Ответ приходит после завершения оценки.

Получите JWT, подставив логин и пароль из `config.env`:

```bash
curl -sS http://127.0.0.1:8000/auth/token \
  --data-urlencode 'username=admin' \
  --data-urlencode 'password=ВАШ_ПАРОЛЬ'
```

Скопируйте значение `access_token` и задайте `TOKEN` отдельной командой:

```bash
TOKEN='ВАШ_ACCESS_TOKEN'
```

Через `GET /models` найдите модель с `inference_enabled: true` и
подставьте её ID вместо `1`:

```bash
curl -sS http://127.0.0.1:8000/experiments \
  -H "Authorization: Bearer $TOKEN" \
  -H 'Content-Type: application/json' \
  -d '{
    "model_id": 1,
    "dataset_name": "ASL-Sensor-Dataglove",
    "dataset_version": "asl",
    "config": {"splits": ["test"]}
  }'
```

Подставьте `id` из ответа вместо `ID`, чтобы получить метрики эксперимента:

```bash
curl -sS http://127.0.0.1:8000/experiments/ID/metrics
```

Для реализации того же в Swagger нажмите **Authorize**, введите логин и пароль, затем выполните
`POST /experiments` и `GET /experiments/{experiment_id}/metrics`.

## Проверка качества кода

Для проверки кода используются Ruff и mypy. Настройки инструментов
находятся в `pyproject.toml`, инструменты добавлены в dev-зависимости.
Команды для тестов, Ruff и mypy выполняются из директории `backend`.

Установка зависимостей:

```bash
uv sync
```

### Тесты

```bash
uv run pytest -q
```

### Ruff

Используется для линтинга, сортировки импортов и форматирования кода.

Настройки:

- `target-version = "py310"` — целевая версия Python для Ruff;
- `line-length = 88` — длина строки при форматировании;
- `E4`, `E7`, `E9` — базовые проверки стиля и ошибок в коде;
- `F` — неиспользуемые импорты, неопределённые переменные и другие ошибки;
- `I` — сортировка импортов.

Проверка кода:

```bash
uv run ruff check app
uv run ruff format --check app
```

Автоматическое исправление и форматирование:

```bash
uv run ruff check app --fix
uv run ruff format app
```

### Mypy

Используется для статической проверки типов.

Настройки:

- `check_untyped_defs = true` — проверка функций без аннотаций типов;
- `pydantic.mypy` — поддержка моделей и настроек Pydantic.

Запуск проверки:

```bash
uv run mypy app
```

### Pre-commit

Автоматически запускает Ruff и mypy перед коммитом при изменениях
в директории `backend`. Использует зависимости, установленные через `uv`.

Конфигурация находится в `.pre-commit-config.yaml` в корне репозитория.

Для подключения Git-хуков необходимо один раз выполнить из корня репозитория:

```bash
uv run --project backend pre-commit install
```

Ручной запуск всех проверок из корня репозитория:

```bash
uv run --project backend pre-commit run --all-files
```

Если одна из проверок не пройдена, коммит не будет создан.
Необходимо исправить ошибки и повторить коммит.