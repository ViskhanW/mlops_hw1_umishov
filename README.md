# London Listings Price Prediction

регрессия для предсказания `price` по характеристикам объявлений из `prepared/listings.csv` в Yandex Object Storage.

## Данные и постановка задачи

- Источник: `s3://mlops26-course-bucket/prepared/listings.csv`.
- Целевая переменная: `price`.
- Группирующий идентификатор: `listing_id` (не передаётся модели как признак).
- Числовые признаки: `latitude`, `longitude`, `accommodates`, `bathrooms`, `bedrooms`, `beds`, `minimum_nights`.
- Категориальные признаки: `snapshot_date`, `neighbourhood_cleansed`, `property_type`, `room_type`.
- Модель: `GradientBoostingRegressor` с `log1p`-преобразованием target через `TransformedTargetRegressor`; предсказания автоматически возвращаются в исходную шкалу `price`.
- Разделение: `GroupShuffleSplit` по `listing_id`, чтобы снимки одного объявления не попадали одновременно в train и test.
- Полные дубликаты удаляются; повторные снимки одного `listing_id` в разные даты сохраняются.

Эксперимент дал log-target: MAE ≈ 93.35, RMSE ≈ 351.61, R² ≈ 0.215 на тесте.

## Структура

```text
.
├── notebooks/
│   ├── 01_training.ipynb
│   ├── 02_pipeline.ipynb
│   └── 03_mlflow.ipynb
├── src/
│   ├── data.py
│   ├── pipeline.py
│   └── train.py
├── api/
│   ├── __init__.py
│   └── app.py
├── tests/
│   ├── conftest.py
│   ├── test_data.py
│   ├── test_pipeline.py
│   └── test_api.py
├── .github/
│   └── workflows/
│       └── tests.yml
├── artifacts/
├── app.py
├── Dockerfile.train
├── Dockerfile.api
├── compose.yaml
├── requirements.txt
├── requirements-dev.txt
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

`train` читает данные из S3, обучает Pipeline и записывает `model.pkl` в volume `model_data`. API зависит от `train` с `condition: service_completed_successfully`, поэтому запускается только после успешного обучения. API подключает тот же volume только для чтения и не обучает модель снва.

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

## MLflow

Реализовано в ноутбуке notebooks/03_mlflow.ipynb.

там сравниваются две конфигурации GradientBoostingRegressor с разным количеством деревьев: 100 и 200.

MLflow используется для:

логирования гиперпараметров модели;

сохранения метрик MAE, RMSE и R² на тестовой выборке;

сохранения обученного sklearn Pipeline в качестве артефакта каждого запуска;

сравнения результатов экспериментов с помощью mlflow.search_runs();

загрузки сохраненной модели и проверки совпадения предсказаний.

Для локального хранения метаданных используется SQLite. Артефакты экспериментов сохраняются локально.



## Тестирование

Для тестирования используется pytest. Тесты находятся в директории tests/.

Установка зависимостей для разработки и тестирования:

python -m pip install -r requirements-dev.txt

Запуск всех тестов:

python -m pytest -v

Тесты проверяют:

разбор S3 URI, чтение CSV с использованием mock-объектов и валидацию данных;

преобразование признаков и получение предсказаний через sklearn Pipeline;

сохранение и загрузку Pipeline с проверкой совпадения предсказаний;

работу FastAPI endpoint POST /predict с использованием TestClient.

Тестирование не требует реального доступа к S3, полного обучения модели или запущенного Docker API. Для проверки используются небольшие искусственные данные и тестовые объекты.

## Workflow

Для автоматического запуска тестов используется GitHub Actions.

Workflow находится в .github/workflows/tests.yml.

Проверки запускаются автоматически при:

отправке изменений (push);

создании или обновлении Pull Request (pull_request).

В рамках workflow устанавливается Python 3.13, устанавливаются зависимости из requirements-dev.txt и выполняются все тесты pytest.

CI не требует доступа к S3, Docker или отдельному MLflow-серверу.


## Streamlit

Для анализа и сравнения результатов инференса реализовано локальное Streamlit-приложение app.py.

Запуск:

python -m pip install -r requirements-dev.txt
python -m streamlit run app.py

Приложение предоставляет следующие возможности:

загрузка CSV-файлов с предсказаниями для базовой и новой выборок;

отображение количества объектов и описательных статистик;

сравнение распределений предсказанных цен с помощью наложенных гистограмм;

сравнение медиан, квартилей, разброса и выбросов с помощью boxplot.

Формат входных данных

CSV-файл должен содержать столбец predicted_price с числовыми значениями предсказаний.

Пример:

predicted_price
120.5
145.0
98.7
210.3

Для сравнения необходимо загрузить два файла: Baseline sample и New sample.

Истинные значения целевой переменной для анализа распределений не требуются.
