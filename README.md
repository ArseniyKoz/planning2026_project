# Бенчмарк MPC для обхода препятствий

**Что сдать** — pull request в `main` с вашим методом MPC и сравнением с `full-soc`. Измеряем время до плана с проверенным зазором между узлами и заданной точностью по стоимости.

## Первый запуск

Нужны доступ к репозиторию, Git, GitHub CLI и `uv`.

```sh
gh auth login --hostname github.com
gh repo clone ArseniyKoz/planning2026_project
cd planning2026_project
git switch -c method/my_mpc
```

## Добавить метод

Создайте файл `methods/my_mpc/__init__.py`. Замените расчёт `controls` своим алгоритмом. Передайте в `emit` массив ускорений формы `(case.horizon, 2)` в м/с². [Пример метода](methods/adaptive_intervals/__init__.py) · [Поля задачи](mpcbench/collision/problem.py)

```python
def solve_collision(case, emit, rng):
    controls = case.accel_reference.copy()
    emit(controls)
```

## Проверить

Первая команда проверяет подключение на 4 задачах. Вторая сравнивает метод с `full-soc` на 70 задачах при дедлайне 100 мс. Эталон добавляется автоматически.

```sh
uv run --locked python -m mpcbench --experiment collision-smoke --method my_mpc --out results/my_mpc/smoke-01
uv run --locked python -m mpcbench --experiment collision-dev --method my_mpc --deadline-ms 100 --out results/my_mpc/dev-01
```

## Что лежит в `results/`

Здесь хранятся локальные отчёты и кэш данных. Стенд создаёт каталог прогона по пути из `--out`. Без этого флага именем служат дата и время UTC. Для следующего замера укажите новое имя, например `dev-02`. Git игнорирует `results/`.

```text
results/
  my_mpc/dev-01/          # результат второй команды
    summary.csv           # итог по методам — откройте первым
    trials.csv            # одна строка на попытку
    events.jsonl          # кандидаты и результаты их проверки
    manifest.json         # параметры запуска, версии и сведения о машине
  navigation-corpus-v1/   # кэш входных данных, появляется при работе с полным корпусом
```

В полном прогоне `navigation-full` подробные измерения хранятся в `results.sqlite3`. Итоговая таблица также называется `summary.csv`.

## Отправить

Опишите метод одним предложением. Из `results/my_mpc/dev-01/summary.csv` возьмите строки `scope=all` для `my_mpc` и `full-soc`. В PR укажите попытки (`trials`), решения с сертификатом (`at_gap`), пропуски дедлайна (`missed_gap_deadline`), p95 времени до сертификата (`p95_first_gap_ms`) и ошибки (`errors`).

Если добавили зависимость через `uv add`, включите в коммит `pyproject.toml` и `uv.lock`.

```sh
git add -- methods/my_mpc
git commit -m "Add my_mpc"
git push -u origin HEAD
gh pr create --base main
```

Итоговый прогон всех методов организатор выполняет на одной машине. [Полный корпус и метрики](experiments/data/navigation-full.md) · [Другие эксперименты](experiments/README.md)
