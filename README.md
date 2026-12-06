# London Listings Price Prediction

Индивидуальный ML-проект: регрессия для предсказания `price` по характеристикам объявлений из `prepared/listings.csv` в Yandex Object Storage.

## Данные и постановка задачи

- Источник: `s3://mlops26-course-bucket/prepared/listings.csv`.
- Целевая переменная: `price`.
- Группирующий идентификатор: `listing_id` (не передаётся модели как признак).
- Числовые признаки: `latitude`, `longitude`, `accommodates`, `bathrooms`, `bedrooms`, `beds`, `minimum_nights`.
- Категориальные признаки: `snapshot_date`, `neighbourhood_cleansed`, `property_type`, `room_type`.
- Модель: `GradientBoostingRegressor` с `log1p`-преобразованием target через `TransformedTargetRegressor`; предсказания автоматически возвращаются в исходную шкалу `price`.
- Разделение: `GroupShuffleSplit` по `listing_id`, чтобы снимки одного объявления не попадали одновременно в train и test.
- Полные дубликаты удаляются; повторные снимки одного `listing_id` в разные даты сохраняются.

Предварительный эксперимент на 19 191 строке после удаления точных дубликатов дал для log-target: MAE ≈ 93.35, RMSE ≈ 351.61, R² ≈ 0.215 на групповом тестовом наборе. Значения могут немного отличаться в зависимости от версии библиотек и точных данных в бакете.

## Структура

```text
.
├── notebooks/
│   ├── 01_training.ipynb
│   └── 02_pipeline.ipynb
├── src/
│   ├── data.py
│   ├── pipeline.py
│   └── train.py
├── api/
│   └── app.py
├── artifacts/
├── Dockerfile.train
├── Dockerfile.api
├── compose.yaml
├── requirements.txt
├── .env.example
├── .gitignore
└── .dockerignore
```

## Локальный запуск обучения

Требуется Python 3.11+.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Заполните `.env` свежими Yandex Object Storage credentials (`AWS_ACCESS_KEY_ID` и `AWS_SECRET_ACCESS_KEY`). Не добавляйте `.env` в Git. Затем:

```bash
set -a
source .env
set +a
python -m src.train
```

По умолчанию модель сохраняется в `artifacts/model.pkl`. Путь можно изменить через `MODEL_PATH`.

## Docker Compose

Установите Docker Engine и Docker Compose plugin, затем заполните `.env` по `.env.example`.

```bash
docker compose config -q
docker compose up --build -d
docker compose ps -a
docker compose logs train
docker compose logs api
```

`train` читает данные из S3, обучает Pipeline и записывает `model.pkl` в именованный volume `model_data`. API зависит от `train` с `condition: service_completed_successfully`, поэтому запускается только после успешного обучения. API подключает тот же volume только для чтения и не обучает модель повторно.

Проверка:

```bash
curl http://localhost:8000/health
```

Пример запроса (значения иллюстративные):

```bash
curl -X POST http://localhost:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{
    "latitude": 51.5111,
    "longitude": -0.19825,
    "accommodates": 2,
    "bathrooms": 1,
    "bedrooms": 1,
    "beds": 1,
    "minimum_nights": 4,
    "snapshot_date": "2026-09-17",
    "neighbourhood_cleansed": "Kensington and Chelsea",
    "property_type": "Entire rental unit",
    "room_type": "Entire home/apt"
  }'
```

API возвращает `predicted_price`.

## Важные замечания

- Входные данные API — исходные признаки; импутация и One-Hot Encoding выполняются сохранённым sklearn Pipeline.
- `listing_id` используется только для группового разбиения, чтобы избежать утечки между train и test.
- Категории, которых не было при обучении, обрабатываются `OneHotEncoder(handle_unknown="ignore")`.
- Числовые пропуски заполняются медианой, категориальные — наиболее частым значением. Статистики вычисляются только на train при `fit`.
- Для log-target все значения `price` должны быть строго положительными.
- После обновления данных или кода обучения пересоберите и перезапустите сервисы: `docker compose up --build --force-recreate`.
