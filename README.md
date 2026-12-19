# ditmos — скоринг риска устройств на T+1

Воспроизводимый пайплайн: обучение на срезе T (`train_binar.csv`) и применение к произвольному срезу T+1 (`test_binar.csv` / `test_features.csv`) с выдачей калиброванного `score`, бинарного `alert` по политике Top-K с бюджетом и отчёта валидации. Есть автономный CLI и FastAPI-сервис на общем ядре.

## Быстрый старт

Требуется `uv` и Python 3.11+ (проект проверен на 3.12); для запуска только API достаточно Docker (`docker compose up --build`, см. ниже). Сырые CSV в репозиторий не коммитятся: положите их в `data/raw/` или передайте пути параметрами.

```bash
uv sync --frozen

# (опционально) label-free копия T+1: все колонки кроме label, исходник не меняется
uv run --frozen python -m ditmos prepare \
  --input data/raw/test_binar.csv \
  --output artifacts/test_features.csv

# обучение (одна команда): fit/calibration/evaluation, артефакт в artifacts/model
uv run --frozen python -m ditmos train \
  --train data/raw/train_binar.csv \
  --artifact-dir artifacts/model \
  --alert-budget 0.05 --seed 42

# инференс: выходной CSV id,score,alert + JSON отчёт валидации
uv run --frozen python -m ditmos predict \
  --model-dir artifacts/model \
  --input artifacts/test_features.csv \
  --output artifacts/predictions.csv \
  --report artifacts/validation_report.json

# локальная проверка полного label-free T+1 (не оценка качества)
uv run --frozen python scripts/verify_unlabeled.py \
  --input artifacts/test_features.csv --artifact artifacts/model

# кривая recall/precision vs бюджет и сравнение с порогом (по train)
uv run --frozen python scripts/policy_curve.py \
  --train data/raw/train_binar.csv --artifact artifacts/model --output artifacts/policy_curve.json

# train-only исследовательские гипотезы (без test label):
# 1) current-status survival + синтетика prevalence vs incidence
uv run --frozen python scripts/survival_hypothesis.py \
  --train data/raw/train_binar.csv --output artifacts/survival_hypothesis.json
# 2) rolling validation: age-balanced и структурные признаки
uv run --frozen python scripts/model_experiments.py \
  --train data/raw/train_binar.csv --output artifacts/model_experiments.json

# тесты
uv run --frozen pytest
```

EDA (только признаки T+1, `label` test не читается):

```bash
uv run --frozen python scripts/eda.py \
  --train data/raw/train_binar.csv --test data/raw/test_binar.csv --output artifacts/eda.json
```

FastAPI (локально):

```bash
uv run --frozen uvicorn ditmos.api:app --host 127.0.0.1 --port 8123
# GET /health, GET /model-info
# POST /predict  multipart/form-data file=<CSV>, query strict=true|false
# Для дефолтных лимитов (50 МБ / 100 000 строк) используйте мини-батч:
uv run --frozen python - <<'PY'
import pandas as pd
pd.read_csv(
    "artifacts/test_features.csv", nrows=20, dtype=str, keep_default_na=False
).to_csv("artifacts/test_features_mini.csv", index=False)
PY
curl -s -F "file=@artifacts/test_features_mini.csv" "http://127.0.0.1:8123/predict"
# Для полного T+1 (63 МБ, 434 863 строки) поднимите лимиты:
# DITMOS_MAX_UPLOAD_BYTES=70000000 DITMOS_MAX_ROWS=500000 uv run --frozen uvicorn ditmos.api:app --port 8123
```

FastAPI в Docker (одна команда):

```bash
docker compose up --build
```

- Образ multi-stage: builder ставит production-зависимости через `uv sync --frozen --no-dev`, runtime содержит только `.venv`, код и `libgomp1` для LightGBM; процесс запускается через `gunicorn` + `uvicorn-worker` (`gunicorn.conf.py`).
- Артефакт модели не вшивается в образ: каталог `./artifacts` монтируется read-only в `/app/artifacts`; поэтому перед запуском обучения нужен локальный `artifacts/model` (команда `train` выше). Если модели нет — сервис стартует, `/health` отвечает 200 (`modelLoaded: false`), `/predict` возвращает 503.
- В compose подняты лимиты под полный T+1 (`DITMOS_MAX_UPLOAD_BYTES=70 МБ`, `DITMOS_MAX_ROWS=500000`), один воркер (`WEB_CONCURRENCY=1`), healthcheck на `/health`.
- Проверка: `curl -s http://127.0.0.1:8123/health`; `curl -s -F "file=@artifacts/test_features_mini.csv" http://127.0.0.1:8123/predict`; остановить — `docker compose down`. Если порт 8123 занят: `DITMOS_API_PORT=18123 docker compose up --build`.

Настройки (переменные окружения `DITMOS_*`, `pydantic-settings`, frozen): `DITMOS_ARTIFACT_DIR` (по умолчанию `artifacts/model`), `DITMOS_MAX_UPLOAD_BYTES` (50 МБ), `DITMOS_MAX_ROWS` (100 000), `DITMOS_MAX_CONCURRENCY` (4).

## Структура

- `src/ditmos/` — ядро: `schema.py`, `features.py`, `validation.py`, `policy.py`, `artifact.py`, `train.py`, `predict.py`, `io.py`, `utils.py`, CLI `__main__.py`.
- FastAPI по слоям: `api.py` (app/lifespan/middleware), `config.py`, `middleware.py` (ASGI-лимит тела), `routers/` (тонкие роуты), `handlers/` (оркестрация, HTTP-маппинг, Pydantic-ответы), `services/` (тяжёлое синхронное ядро), `schemas/` (CamelSchema DTO), `exceptions.py`.
- `scripts/` — `eda.py`, `verify_unlabeled.py`, `policy_curve.py`, `survival_hypothesis.py`, `model_experiments.py`.
- `tests/` — pytest-тесты, `tests/golden/` — нормативные и регрессионные эталоны (см. `tests/golden/README.md`).
- `openspec/changes/device-risk-scoring-service/` — proposal/specs/design/tasks.
- `artifacts/`, `data/raw/` — gitignored (генерируемые артефакты и входные данные).

## Контракт и поведение

- Вход модели: CSV с `id`, `data1..data18`, `flag1..flag19`, `add1`, `add2`; порядок колонок любой; `label`, `index`/`Unnamed: 0` и лишние колонки игнорируются с предупреждением. Значения `label` не передаются в вычислительные модули: при чтении T+1 колонка исключается из `usecols`, а `prepare` потоково переписывает CSV, пропуская колонку `label` (значения не используются и дальше не идут). `id` и `flag*` читаются строго как строки (`keep_default_na=False`), поэтому `00`, `NA`, `NULL` не превращаются в числа/NaN и `score` не зависит от состава батча.
- **Семантика признаков (схема 1.1, после аудита алгебры):** модельные события — только `data1..data15`; `data17` исключён (в train это `data16 - max(data1..15)`, в T+1 формула меняется на `23265 - max(data1..15)` — feature definition drift); `add2 = data16 / flag19` и абсолютный `data16` не входят в модельные признаки как прокси времени; `flag18 = data12 - data9` используется как числовой `flag18_value`, а не one-hot категория; `data18` — отдельный `device_age = data16 - data18`; каноническая `last_event_recency` считается из `data1..data15` на обоих срезах. Колонки `data16`, `data17`, `add2` остаются в контракте входа и проверяются валидацией/drift-отчётом, но модель на них не опирается.
- Выход CLI: CSV `id,score,alert` в порядке входных строк; `score ∈ [0, 1]` (калиброванный), `alert ∈ {0, 1}`. Без `--report` полный JSON-отчёт валидации печатается в stderr; с `--report` пишется в файл.
- Политика: `top_k_budget`, по умолчанию `B = 0.05`; `K = floor(B * N)` через точную дробь из `Decimal` (например, `0.29 * 100 = 29`, экстремальная точность тоже корректна), ровно `K` лучших по неокруглённому `score` (tie-break: `id` по возрастанию), бюджет на батч. `B = 0` или `K = 0` → все `alert = 0`.
- Валидация: структурные ошибки (missing column, нечисловое значение, `±inf`, невалидный `data16`, пустой/дублирующийся `id`, дубли заголовков, пустой/нечитаемый CSV и слишком длинный заголовок) → отказ без частичных предсказаний; восстановимые аномалии (пропуски, отрицательные/будущие события, новые `id`, неизвестные категории, пропущенные категории, `add*` вне диапазона обучения, пустой числовой столбец) → безопасная обработка + предупреждения с count/ratio; drift-метрики (unknown/new категории, TV частот, новые `id`, сдвиг медиан/IQR, доля ненулевых, аномалии) → предупреждения, в `--strict`/`strict=true` — отказ.
- CLI exit codes: `0` успех (включая warnings), `2` структурная/strict-ошибка или нечитаемый вход, `1` нет файла/артефакта и прочие ошибки. При отказе существующий выходной CSV не изменяется; новый не создаётся; совпадение путей входа/выхода/отчёта запрещено.
- API: `POST /predict` (multipart CSV, query `strict`, по умолчанию `false`) → 200 `{predictions, validationReport}`; 400 нечитаемое тело/пустой файл/битый заголовок; 413 размер/строки (лимит тела проверяется ASGI-middleware до multipart-парсинга, включая запросы без `Content-Length`); 422 структурные ошибки или strict-отказ; 503 модель не загружена; `/health` отвечает 200 даже без модели (`modelLoaded: false`); `/model-info` отдаёт версию схемы, признаки, политику и её метрики. Инференс, сборка Pydantic-ответа и его JSON-сериализация выполняются в worker-пуле под семафором, в event loop остаётся только отправка готовых байтов.
- Артефакт (`artifacts/model/`): `model.joblib` (модель, препроцессор, калибратор), `schema.json`, `reference_stats.json` (статистики полного T для drift, включая min/max числовых для проверки диапазона `add*`), `known_ids.json.gz` (хеши `id`, не сырые id), `policy.json`, `metrics.json`, `metadata.json`. Не содержит `id → label` и статистик `label` T+1.

## Проверка корректности

- **Проверенные train-only гипотезы:** `scripts/survival_hypothesis.py` (синтетика: prevalence AUC 0,893 → на новых событиях 0,203; fitted survival ≈ oracle 0,968; реальный train: age-only isotonic AUC 0,737/Brier 0,189, Weibull k≈15,8, когорты после возрастной стандартизации не выравниваются) и `scripts/model_experiments.py` (rolling 3 фолда: age-balanced, structural M1/M2 — ни один не прошёл заранее зафиксированные критерии; baseline 1.1 оставлен). Детали — `ANALYSIS.md` §8.
- **Нормативные golden**: `tests/golden/feature_cases.csv` + `feature_expected.csv`, `policy_cases.json` (вручную из спеки); нормативные тесты метрик/валидации/drift в `tests/`.
- **Независимая reference-реализация** признаков (скалярные формулы только в тестах) на 50–100 строках; метаморфные инварианты (сдвиг timestamps+data16, будущее событие, порядок колонок, замена `id`).
- **Регрессионный golden**: `tests/golden/synthetic_batch.csv` (синтетический вход без label), `synthetic_predictions.csv` + `.meta.json`; выборка представительная (промежуточные вероятности, отделённая граница K=5 с `boundary_gap > 1e-4`, а не вырожденные 0/1), сравнивается по `id` в строгом порядке (состав колонок → число строк → уникальность `id` → последовательность `id` → `score` с `abs_tol=1e-6` без округления → точный `alert` → независимая проверка Top-K) для CLI и API. Автоперезапись golden запрещена; отдельные тесты политики проверяют ties и граничные бюджеты.
- **Аудит утечек**: тест проверяет, что `read_snapshot_csv` не включает `label` в `usecols`, значения `label` не влияют на предсказания/EDA, инференс-модули не обращаются к значениям `label`, артефакт не содержит `id → label`/сырых id.
- **Обобщение без test-метки**: синтетика с сильным сигналом → ROC-AUC > 0.8, с независимой меткой → 0.45–0.55; тест перестановки evaluation-меток (модель/калибратор/политика не меняются); замороженность инференса и независимость `score` от батча/`id`.
- **Acceptance T+1**: `scripts/verify_unlabeled.py` независимо читает входную колонку `id` и проверяет на полном label-free срезе точное совпадение последовательности `id` с входом, число/порядок строк, конечность/диапазон скора, ровно `floor(B*N)` алертов и Top-K, отсутствие `label` в выходе, наличие обязательных drift-полей отчёта. Результаты реального прогона и метрики — в `ANALYSIS.md`.

## Архитектурные решения и компромиссы

- **Один вычислительный слой для CLI и API** — одинаковые валидация/препроцессинг/политика исключают расхождение результатов; API — тонкие роуты → handler → service с Pydantic CamelSchema.
- **Хронологический split fit / calibration / evaluation по `data16`** — имитирует переход T → T+1; случайный split завысил бы метрики. Строгая изоляция: гиперпараметры и бюджет фиксируются до evaluation, калибратор учится только на calibration, evaluation — только итоговые метрики, сериализуется ровно оценённая модель.
- **Top-K на батч, а не фиксированный порог** — при сдвиге распределения порог нарушает бизнес-ограничение по доле алертов (в нашем прогоне порог q95 с calibration дал на evaluation 0.93% вместо 5%); Top-K гарантирует `K = floor(B*N)` и остаётся ранжированием.
- **Признаки относительно `data16`, маскирование будущих/отрицательных событий, один unknown/rare-бакет** — защита от утечек будущего и устойчивость к новым категориям/устройствам T+1.
- **Мягкий режим по умолчанию + явный `strict`** — T+1 заведомо содержит новые устройства/категории и дрейф; структурные ошибки отклоняем всегда, дрейф отражаем предупреждениями, жёсткий отказ доступен явно.
- **Самодостаточный артефакт, без доступа к train при инференсе** — stateless-трансформер и read-only модель; `score` зависит только от строки и артефакта.
- **FastAPI: весь тяжёлый путь, включая сборку и JSON-сериализацию ответа, в ограниченном threadpool под семафором (`n_jobs=1`), лимит тела на ASGI-middleware, `max_rows + 1` при чтении CSV** — event loop не блокируется (`/health` отвечает во время долгого `/predict` и во время подготовки ответа), память/CPU ограничены, 413 приходит до парсинга multipart. Process pool/очередь для продакшена — сознательно не делали ради объёма ТЗ.
- **Честные границы ML-постановки:** в train `label` — вероятностная функция возраста/истории: positives имеют возраст ≥5478 дн (≈15 лет) и последнее событие ≤367 дн (≈год), внутри этого условия 63,5% positives (recall≈1, precision 0,635); ни одно поле/простое правило не даёт детерминированной метки. При переходе T→T+1 у каждого из 303 425 старых устройств появляется ровно одно новое событие (`0 → new`) за 1–89 дней до нового среза, `Δdata16` median 579 дн, `data18` не меняется; в T+1 свежее событие у 100% строк, `age≥5478` у 76,3%, а positives (внешняя пост-фактум проверка) 1,377% — train-правило не переносится. Внутренние метрики — proxy на T; внешняя проверка замороженной схемы 1.1 дала precision 1,63%/recall 5,91%/lift 1,18×. На одном срезе без T-1/размеченного перехода задача нового события неидентифицируема; нужны семантика `label`, тип события/окно и исторический размеченный срез. **Итоговое решение:** оставить схему 1.1 как baseline без ложных заявлений о качестве T+1.
- **Сознательно не делали:** аутентификацию, БД/очереди, оркестрацию, онлайн-мониторинг, оценку на `label` T+1, коммит реальных label-free сэмплов T+1. В проде доработали бы: process pool/воркеры для инференса, мониторинг дрейфа и базовой частоты, регулярный пересмотр калибровки/бюджета, оценку на новом размеченном срезе вне пайплайна, конфигурируемые пороги drift под SLO.

## Работа с ИИ-инструментами

- **Что делегировалось агентам:** первичный анализ данных и EDA-план, проектирование OpenSpec (proposal/specs/design/tasks), реализация кода и тестов по TDD, генерация нормативных/регрессионных golden, прогон реального конвейера, подготовка `ANALYSIS.md`/`README.md`. Независимое архитектурное ревью (несколько раундов) и проверка плана выполнялись GPT-ревьюером; замечания разбирались и исправлялись.
- **Найденные ошибки/утечки/неудачные предложения и исправления:**
  - в первичный план EDA агент включил статистики `label` тестового среза (долю положительного класса, совпадение меток) — это прямое нарушение запрета «не подглядывать в test label». Поймано на архитектурном ревью GPT; все такие числа удалены из артефактов, введена label-free проекция чтения T+1, тесты инвариантности и аудит исходников;
  - первая версия протокола позволяла выбирать калибровку/политику на evaluation-блоке (оптимистичная оценка) — исправлено строгой изоляцией fit/calibration/evaluation и тестом перестановки evaluation-меток;
  - `floor(0.29 * 100)` в двоичной арифметике даёт 28 вместо 29 — перевели расчёт `K` на `Decimal` и добавили нормативный тест;
  - лимит размера загрузки FastAPI через чтение `UploadFile` в обработчике не гарантировал отсечение до multipart-парсинга (FastAPI превращал исключение в 400) — перенесли проверку в ASGI-middleware с буферизацией до лимита и отдельным тестом без `Content-Length`;
  - попытка сделать «вторую полную реализацию» препроцессинга и golden на реальном T+1 отклонена после ревью GPT: оставили маленькую скалярную reference-реализацию в тестах и синтетический golden, реальные label-free сэмплы не коммитим (только локальный `verify_unlabeled.py`);
  - `SimpleImputer` в бейзлайне ругался на полностью пустые колонки — включили `keep_empty_features=True`;
  - первичные тесты содержали ошибочные ручные ожидания (`floor(0.05*12)` и recall на неполном бюджете) — исправлены до фиксации эталонов;
  - финальное GPT-ревью нашло зависимость `score` от типа колонок в CSV-батче (pandas сам выводил int/str для `flag*`): зафиксировали строковое чтение `id`/`flag*` с `keep_default_na=False` и добавили CSV-регрессию;
  - сборка Pydantic-ответа и сериализация выполнялись на event loop — перенесли в worker под семафор и добавили тест отзывчивости `/health` на этой стадии;
  - не хватало диагностик `add*` вне диапазона обучения, `new_ids` и пропущенных категорий — добавили min/max в статистики, предупреждения с count/ratio и нормативные тесты;
  - слишком длинный заголовок CSV давал HTTP 500 (`csv.Error`) — обработали как контролируемую ошибку 400/exit 2;
  - `verify_unlabeled` не сверял порядок входных/выходных `id` и drift-поля — добавили независимое чтение `id`, проверки и негативный тест с перестановкой;
  - `floor(B*N)` через Decimal мог округлить произведение на экстремальной точности — перевели на точную дробь из Decimal;
  - регрессионный golden был вырожден (много одинаковых 0/1 на границе K) — заменили на представительную синтетическую выборку с промежуточными вероятностями и отделённой границей K;
  - после повторного чтения ТЗ GPT нашёл пропущенные алгебраические зависимости: в train `data17 = data16 - max(data1..15)`, а в T+1 `data17 + max(data1..15) = 23265` (смена формулы — feature definition drift); `add2 * flag19 = data16`; `flag18 = data12 - data9`; `data18 <= data16`. Из-за этого модель использовала `data17_recency` как абсолютное время и `add2` как прокси `data16`. Переписали признаки (схема 1.1), обновили golden/тесты и переобучили артефакт;
  - предыдущий вывод «бейзлайн лучше LightGBM на бюджете 5%» после исправления признаков изменился: LightGBM лучше по всем метрикам, калибровка теперь улучшает Brier; `ANALYSIS.md` обновлён. При этом семантика цели T vs T+1 остаётся неподтверждённой и описана как ограничение;
  - по рекомендации GPT исправлен синтетический survival-эксперимент (независимые train/eval, fitted Weibull vs oracle в равных условиях) и проверены age-balanced LightGBM, структурные M1/M2 и текущий статус-выживаемость на rolling-валидации. Ни один кандидат не прошёл заранее зафиксированные train-only критерии (age-balanced ухудшил within-age AUC, структурные дали +0.003–0.004 AUC лишь в 1 из 3 фолдов и падение global lift на ~5.3–5.4%; survival-допущения на реальном train не подтверждены) — production-модель 1.1 оставлена, отрицательные результаты зафиксированы в `ANALYSIS.md` §8;
  - после deep-dive GPT найдены границы train.label (age≥5478≈15 лет, recency≤367≈1 год, внутри условия 63,5% positives), инвариант T→T+1 (ровно одно новое событие `0→new` у каждого старого устройства, Δdata16 median 579 дней, data18 в днях, flag19 меняется у 97,7%), проверили условный AUC внутри области допуска (0,74–0,90), геометрию `age×recency`, `A_event = max(data1..15)-data18` (не порог), явные признаки истории последних событий (+0,002 AUC, критерии не пройдены). При проверке «сырых» фичей я сначала получил ложный AUC 0,975 из-за бага с индексами при `temporal_split`; после исправления raw temporal AUC 0,8289 vs схема 1.1 0,8486, rolling raw 0,8573 vs 0,8881 — сырые колонки преимущества не дают. Случайная CV 0,975 — инфляция из-за временной структуры. Внешняя проверка замороженной схемы 1.1 (read-only, после заморозки, не использовалась для настройки) дала precision 1,63%, recall 5,91%, lift 1,18×; задача на T+1 без уточнения семантики/перехода остаётся неидентифицируемой — см. `ANALYSIS.md` §2.3, §8.4–8.6.
- **Что проверялось вручную:**
  - нормативные golden-примеры признаков (ручной расчёт `data_i`, давностей, `device_age`, `last_event_recency`, `flag18_value`, `add1`), политики Top-K (ручной расчёт `K`, tie-break, `B=0`, `0.29×100`), метрик (ручной Brier/ROC-AUC/PR-AUC/recall/precision на контрольных примерах) и валидации/drift (порог ровно/чуть выше, `reference=0`, пустые столбцы, новые категории);
  - сверка CLI и API на одном и том же батче (порядок `id`, `score`, `alert`, паритет входов/выходов), проверка кодов возврата, сохранности существующего выходного файла при отказе и запрета совпадающих путей;
  - ручной разбор реальных артефактов перед описанием в `ANALYSIS.md`: EDA (`artifacts/eda.json`), `metrics.json`, `validation_report.json`, `verify.json`, `policy_curve.json`, `survival_hypothesis.json`, `model_experiments.json`; сверка чисел в отчёте с фактическими файлами;
  - **предложение и проверка вариантов решения/гипотез:** сравнение LogisticRegression-бейзлайна с LightGBM (включая калибровку Brier до/после), выбор Top-K vs вероятностного порога (порог q95 с calibration дал 31,8% алертов на evaluation вместо 5% → выбран Top-K на батч), переход схемы признаков 1.0 → 1.1 после аудита алгебры, проверка age-balanced LightGBM, структурных/относительных признаков M1/M2, явных признаков истории последних событий, сырых колонок, current-status survival (изотонина/Weibull/age-only), синтетического эксперимента prevalence vs incidence, условного AUC внутри области допуска, геометрии `age×recency` и `A_event`. Кандидаты отклонялись по заранее зафиксированным train-критериям, а не по test-выборке;
  - **ручная проверка ошибок и инвариантов:** обнаружение и исправление feature definition drift (`data17`, `add2`, `flag18`, `data16`), утечки `label` T+1 в ранний план, зависимости `score` от типа CSV-колонок, блокировки event loop при сборке ответа, HTTP 500 на длинном заголовке, неполной проверки `verify_unlabeled`, вырожденного golden, неточности `Decimal`; отдельно поймана и исправлена ошибка в собственном диагностическом скрипте с индексами при `temporal_split` (ложный raw-AUC 0,975 → корректный 0,8289);
  - **внешняя ручная сверка T+1 (после заморозки):** пользователь/независимый клиент read-only сравнил `predictions.csv` с `test.label` по `id` — это дало precision 1,63%, recall 5,91%, lift 1,18× и подтвердило ограничение переносимости; эти цифры не использовались для изменения признаков, модели или порога. `label` T+1 в самом пайплайне, обучении, EDA и тестах не использовался.

## Чек-лист проверки

```bash
uv sync --frozen
uv run --frozen pytest                     # все тесты, включая golden/audit/API/конкурентность
uv run --frozen python scripts/eda.py --train data/raw/train_binar.csv --test data/raw/test_binar.csv --output artifacts/eda.json
uv run --frozen python -m ditmos prepare --input data/raw/test_binar.csv --output artifacts/test_features.csv
uv run --frozen python -m ditmos train --train data/raw/train_binar.csv --artifact-dir artifacts/model --alert-budget 0.05 --seed 42
uv run --frozen python -m ditmos predict --model-dir artifacts/model --input artifacts/test_features.csv --output artifacts/predictions.csv --report artifacts/validation_report.json
uv run --frozen python scripts/verify_unlabeled.py --input artifacts/test_features.csv --artifact artifacts/model
uv run --frozen python scripts/policy_curve.py --train data/raw/train_binar.csv --artifact artifacts/model --output artifacts/policy_curve.json
```

Ожидаемо: тесты зелёные; `verify_unlabeled` возвращает `ok: true` (включая `id_order_matches_input` и `drift_report_fields_present`) и `alert_count = 21743` для 434 863 строк при бюджете 5%; `validation_report.json` — `accepted_with_warnings` (20 предупреждений, из них 9 drift-срабатываний; `out_of_range_add` по `add2` — отдельное предупреждение, не drift-порог); `predictions.csv` — ровно `id,score,alert` в порядке входа. Реальные артефакты и сырые CSV лежат только локально (`artifacts/`, `data/raw/` — gitignored).
