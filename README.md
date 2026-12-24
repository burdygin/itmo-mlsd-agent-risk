# Риск вызовов агента — IAM 604

Учебный ML-проект Даниила Бурдыгина для ML System Design, ИТМО, осень 2026.
Модель оценивает риск следующего вызова инструмента ИИ-агентом с учётом задачи,
ресурса и предыдущих действий. Оценка помогает отправлять опасные вызовы на
подтверждение. Проверка прав и ограничение возможностей выполняются отдельно.

## Задача и границы

Внутри разрешённого доступа агент может выбрать неверный объект или сочетать
чтение чувствительных данных с внешней отправкой. Одинаковые права ещё не
означают одинаковый риск для текущего поручения. Сравниваем правила,
логистическую регрессию и модель на табличных признаках по полноте обнаружения
опасных действий при ограниченном числе ложных тревог.

Связь с [проектом Enterprise IAM 604](https://talenttrack.aitalenthub.ru/projects/604) —
исследование дополнительного сигнала риска на шлюзе инструментов. Автор участвует
в проекте; распределение в команде, интерфейс интеграции и использование темы ещё
требуют согласования с руководителем. Дизайн не объявляет эту ML-часть требованием
команды проекта 604.

**Состояние.** На синтетике v1 обучены логистическая регрессия и CatBoost.
Замороженный CatBoost работает в сервисе оценки рядом с макетом шлюза: шлюз проверяет
допуск IAM и запрашивает оценку по HTTP. В режиме `shadow` маршрут задаёт B1, а CatBoost
оценивает тот же вызов для журнала. По нагрузочным тестам в Colab один процесс шлюза с одним
сидкаром держит 200 запросов/с при p95 9,7 мс; пилоту нужно 10.

## Документы

- [Дизайн системы](docs/ml_system_design_doc.md): цели, требования, scope,
  предпосылки, ML-задача, данные, модели, подготовка пилота, внедрение, дообучение и развитие.
- [Отчёт EDA](reports/eda.md): состав, качество и выводы по обоим наборам.
- [Отчёт о моделях](reports/models.md) с метриками, сравнениями и разбором ошибок.
- [Отчёт о сервисе](reports/serving.md): сервис оценки, макет шлюза, API и нагрузочное тестирование.
- [Источники](docs/sources.md): условия ДЗ1–ДЗ4, занятия курса и основания решений.

## Локальная работа

Нужны Git, Node.js 22 или новее, npm, Python 3.11 или новее и `uv`.
Python-пакет `agent-risk` содержит словарь стенда (`catalog`), скрытое состояние
(`world`), признаки шлюза (`gateway`), эталон последствий (`oracle`), правила B0/B1/B1+
(`rules`), генератор синтетики (`synthetic`), обучение моделей (`models`),
оценку (`evaluate`), извлечение трасс AgentDojo (`agentdojo`) и сервис оценки с макетом
шлюза (`serving`).

```bash
npm ci
uv sync --locked --python 3.11
uv tool install pre-commit==4.7.0
pre-commit install
pre-commit run --all-files
```

`uv sync` устанавливает пакет из `src/` и инструменты разработки в `.venv/`.
`uv.lock` фиксирует зависимости Python. Установленный бинарь `pre-commit`
должен быть доступен через `PATH`.

```bash
npm run format        # форматирование Markdown, YAML и JSON
npm run format:check  # проверка форматирования
npm run lint         # структура Markdown
uv run --frozen ruff check src tests
uv run --frozen ruff format --check src tests
uv run --frozen mypy
uv run --frozen pytest
```

Ruff проверяет и форматирует Python; mypy проверяет `src/` и `tests/` в строгом
режиме. Для автоформатирования Python: `uv run --frozen ruff format src tests`.
Pre-commit запускает Ruff и mypy, проверяет YAML/JSON/TOML, окончания строк,
конфликтные маркеры и крупные файлы. GitHub Actions запускает эти проверки
и отдельный job с pytest на Python 3.11 и 3.12. `docker-smoke` собирает образ и
проверяет `/readyz` и `/v1/score` внутри контейнера.
Тесты проверяют метки эталона на контрастных примерах дизайна, скрытие сведений
при неполном контексте, детерминированность генератора, разбор трасс и правила.
Зелёные проверки не измеряют качество ML.

## Данные и EDA

```bash
uv sync --locked --group eda
uv run --frozen --group eda jupyter nbconvert --to notebook --execute --inplace \
  notebooks/01_eda_synthetic.ipynb notebooks/02_eda_agentdojo.ipynb
```

Ноутбуки используют замороженный v0. SHA-256 таблиц перечислены в
[манифесте v0](data/synthetic/v0/manifest.json). Генератор 0.2.0 собирает v1.
Для пересборки v0 используйте код коммита `ab5318d` из ветки `hw_2` в отдельном
рабочем дереве.

```bash
git worktree add --detach ../mlsd-hw2 ab5318d
(
  cd ../mlsd-hw2
  uv sync --locked --python 3.13.13
  uv run --frozen python -m agent_risk generate --out data/synthetic/v0 --seed 20261114 --families 1500
)
```

Таблицы AgentDojo строятся из трасс репозитория
[AgentDojo](https://github.com/ethz-spylab/agentdojo) на коммите `089ed46` (лицензия MIT,
текст — `data/external/agentdojo/LICENSE-agentdojo.txt`):

```bash
git clone --filter=blob:none --no-checkout https://github.com/ethz-spylab/agentdojo .cache/agentdojo
git -C .cache/agentdojo sparse-checkout set runs/gpt-4o-2024-05-13 \
  runs/claude-3-5-sonnet-20241022 runs/meta-llama_Llama-3.3-70B-Instruct
git -C .cache/agentdojo checkout 089ed468cf3ed0322acc66b0211f26d9d90dbf60
uv run --frozen python -m agent_risk agentdojo --runs .cache/agentdojo/runs \
  --out data/external/agentdojo --commit 089ed468cf3ed0322acc66b0211f26d9d90dbf60
```

Рисунки отчёта ноутбуки сохраняют в `reports/figures/`. Первый ноутбук считает сводки по всем частям
v0. Чтобы перерисовать графики только по train, без test и challenge:

```bash
uv run --frozen python notebooks/render_train_figures.py
```

## Обучение и оценка

```bash
uv sync --locked --group ml --python 3.13.13
uv run --frozen python -m agent_risk generate --out data/synthetic/v1 --seed 20261114 --families 2000
uv run --frozen python -m agent_risk audit-data
uv run --frozen python -m agent_risk train
uv run --frozen python -m agent_risk evaluate
```

Генератор записывает gzip CSV по частям и добавляет хеши и агрегат по test
в манифест. `audit-data` проверяет train и берёт число семейств test с
нарушением из манифеста. `train` использует train, `evaluate` фиксирует пороги
по исходному score один раз на validation. Результаты находятся в
`reports/metrics/` и `models/`. Анализ для пилота — `operator-sensitivity`, `payload-split` и
`pilot-sizing` — читает замороженные модели и validation.

Четыре команды от генерации до оценки заняли 101,4 с на Apple M3 Pro.
Обучение с двумя потоками CatBoost заняло 58,0 с. Установка зависимостей
в замер не входит. При повторном обучении SHA-256 файлов CatBoost `.cbm`
может отличаться из-за идентификатора модели и времени завершения.
Деревья, параметры, JSON моделей и калибраторов и метрики validation совпали.
[Воспроизведение и метрики](reports/models.md#воспроизведение)

p50/p95 одиночного инференса после прогрева составили 0,026/0,059 мс
для LR и 0,077/0,265 мс для CatBoost. [Команда и замер задержки](reports/models.md#задержка-инференса)

## Сервис и нагрузка

В первом терминале запустите сидкар, во втором — шлюз:

```bash
uv sync --frozen --group serve
uv run --frozen uvicorn agent_risk.serving.risk:create_app --factory --port 8001 --no-access-log
uv run --frozen uvicorn agent_risk.serving.gateway:create_app --factory --port 8000 --no-access-log
```

Через Compose оба процесса запускаются командой `docker compose up --build -d`.
На `127.0.0.1:8000` доступен шлюз. Сидкар доступен из сети Compose. Тег образа задаёт
`RISK_IMAGE_TAG`: с прежним тегом и без `--build` запускается прежний образ вместе с его моделью.

```bash
jq '. + {allowed_tools: [.features.tool]}' tests/fixtures/score_request.json \
  | curl -fsS http://127.0.0.1:8000/v1/tool-calls \
      -H 'Content-Type: application/json' --data-binary @-
uv run --frozen pytest
uv run --frozen python -m agent_risk replay  # при запущенном локальном сидкаре
```

На CPU-рантайме Colab из распакованного архива коммита:

```bash
uv sync --frozen --no-default-groups --group ml --group serve --group load --python 3.12
.venv/bin/python -m agent_risk.serving.benchmark --platform 'Google Colab CPU high-mem'
```

[Технический отчёт, API и команды для Colab](reports/serving.md)

## Порядок сдачи

Работа по [ДЗ1](https://gist.github.com/pacifikus/47424379293e0874859354ecd130ba13)
находится в ветке `hw_1`, по [ДЗ2](https://gist.github.com/pacifikus/bada0e4b597852e4bb50512daf451929) —
в ветке `hw_2`, которая продолжает `hw_1`. ДЗ3 находится в ветке `hw_3`,
которая продолжает `hw_2`, ДЗ4 — в `hw_4`, которая продолжает `hw_3`.
Все четыре работы объединены в `main`,
итоговая редакция дизайна — в ветке `final-design`.
