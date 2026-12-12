# Бенчмарк MPC для обхода препятствий

Бенчмарк сравнивает методы MPC на одинаковых задачах обхода движущихся препятствий. Основная метрика — время до плана с проверенным зазором между узлами и заданной точностью по стоимости. Эталон — `full-soc`.

## Первый запуск

Нужны Git и [uv](https://docs.astral.sh/uv/getting-started/installation/). Данные для четырёх тестовых задач входят в репозиторий.

```sh
git clone https://github.com/ArseniyKoz/planning2026_project.git
cd planning2026_project
uv run --locked python -m mpcbench --experiment collision-smoke
```

## Полный прогон

Эта команда из корня репозитория выбирает весь корпус navground и ACME для итогового сравнения.

```sh
uv run --locked python -m mpcbench --experiment navigation-full --mode both --out results/full-run
```

`navigation-full` по умолчанию запускает `replay` на одинаковых входах. Флаг `--mode both` добавляет `closed-loop` с исполнением действий. Для пяти штатных методов это 191 421 875 вызовов в `replay` и до стольких же в `closed-loop`. Ключ `--count` показывает объём до расчёта. Для сравнения своего метода с `full-soc` на всём корпусе добавьте `--method my_mpc`. [Загрузка архивов корпуса](experiments/data/navigation-full.md)

## Участие

Каждый метод размещается в своём пакете `methods/<имя>/`. Для примера `my_mpc` создайте файл `methods/my_mpc/__init__.py`. В функции `solve_collision` передайте свой план в `emit` как массив ускорений формы `(case.horizon, 2)` в м/с². [Пример реализации](methods/adaptive_intervals/__init__.py) · [Поля задачи](mpcbench/collision/problem.py)

```python
def solve_collision(case, emit, rng):
    controls = case.accel_reference.copy()  # замените расчётом своего метода
    emit(controls)
```

Для pull request проверьте подключение на четырёх задачах `collision-smoke`, затем сравните метод с `full-soc` на 70 задачах `collision-dev` при дедлайне 100 мс.

```sh
uv run --locked python -m mpcbench --experiment collision-smoke --method my_mpc
uv run --locked python -m mpcbench --experiment collision-dev --method my_mpc --deadline-ms 100 --out results/my_mpc-dev
```

Метод принимается через pull request в `main`.

- Разместите код, файлы параметров и веса в пакете метода. При новых зависимостях обновите `pyproject.toml` и `uv.lock`. Перед `--resume` стенд сверяет содержимое пакета.
- В описании кратко изложите принцип метода. Для своего метода и `full-soc` приведите из строки `scope=all` в `summary.csv` поля `method`, `trials`, `certified_by_deadline`, `at_gap`, `p95_first_gap_ms` и `errors`. Доля успехов к дедлайну равна `certified_by_deadline / trials`.

## Результаты

Сводка полного прогона из примера — `results/full-run/summary.csv`. Сводка локального сравнения для pull request — `results/my_mpc-dev/summary.csv`. Каталог задаёт `--out`.

| Файл | Содержимое |
|---|---|
| `summary.csv` | `certified_by_deadline` считает попытки, где метод вовремя достиг заданной точности и завершился без ошибки. `at_gap` учитывает также более поздние сертификаты. p95 считается по успешным попыткам. |
| `manifest.json` | Параметры запуска, версии кода и данных, сведения о машине. |
| `trials.csv`, `events.jsonl` | В локальном replay — исход каждой попытки и журнал проверенных кандидатов. |
| `results.sqlite3`, `coverage.csv`, `groups.csv` | В `navigation-full` — измерения по кадрам, охват данных и сводка по группам. |

[Полный корпус navground и ACME](experiments/data/navigation-full.md) · [Конфигурации экспериментов](experiments/README.md)
