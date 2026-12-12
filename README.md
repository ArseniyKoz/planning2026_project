# MPC для обхода движущихся препятствий

Стенд измеряет, как быстро метод MPC строит план движения дискового робота с заданной точностью по стоимости и проверенным зазором на всём интервале между узлами. Эталон `full-soc` решает полную коническую задачу с теми же входами и ограничениями.

## Первый запуск

Нужны Git, GitHub CLI и `uv`. Для клонирования и скачивания данных у вашего аккаунта должен быть доступ к приватному репозиторию. `uv` установит зависимости по `uv.lock`. [Git](https://git-scm.com/downloads) · [GitHub CLI](https://cli.github.com/) · [Установка uv](https://docs.astral.sh/uv/getting-started/installation/)

```sh
gh auth login --hostname github.com
gh repo clone ArseniyKoz/planning2026_project
cd planning2026_project
uv run --locked python -m mpcbench --experiment collision-smoke
```

Данные четырёх коротких задач входят в Git. В столбце `at epsilon` ожидайте **4/4** у `full-soc` и `adaptive_intervals`. Метод `nodes` получает **2/4**, поскольку в двух задачах проверка только концов шага пропускает нарушение проекционного зазора.

Для первого сравнения на реальной записи ACME достаточно одного кадра. Команда скачает архив GMU (6,93 МБ) и выполнит по одной попытке для двух методов.

```sh
uv run --locked python -m mpcbench --experiment navigation-full --scenario acme-gmu-engr_elev_6 --ego human5 --frame 500 --method adaptive_intervals --out results/first-frame
uv run --locked python -m mpcbench --status results/first-frame
```

В `results/first-frame/summary.csv` у обоих методов ожидаются `attempted=1` и `at_gap=1`. Это означает, что в единственной попытке каждый достиг заданной точности к завершению вызова. Для нового прогона выберите свободный путь `--out` или опустите этот флаг. Архив останется в `results/navigation-corpus-v1/` для последующих запусков.

## Добавить метод

Создайте ветку `git switch -c method/fast_mpc` и файл **`methods/fast_mpc/__init__.py`**. Имя каталога станет значением `--method`. Начать можно с метода, который передаёт опорные ускорения через `emit`.

```python
def solve_collision(case, emit, rng):
    emit(case.accel_reference.copy())
    return "finished"
```

Передавайте в `emit(controls)` массив ускорений формы `(H, 2)` в м/с². Функция вызывается синхронно и может предъявить несколько планов. После последней подачи верните строку статуса или `None`. Для случайного выбора используйте переданный генератор `rng`.

```sh
uv run --locked python -m mpcbench --experiment collision-smoke --list-methods
uv run --locked python -m mpcbench --experiment collision-smoke --method fast_mpc --out results/fast-mpc-smoke
uv run --locked python -m mpcbench --experiment collision-dev --method fast_mpc
```

Флаг `--method fast_mpc` выбирает ваш метод и эталон `full-soc`. В `results/fast-mpc-smoke/summary.csv` найдите строку с `scope=all` и `method=fast_mpc`. У примера выше ожидаются `trials=4`, `feasible=3`, `at_gap=2`. На кадре GMU можно повторить команду первого запуска с `--method fast_mpc --out results/fast-mpc-frame`.

<details>
<summary>Поля задачи и проверка кандидата</summary>

| Поле | Содержание |
|---|---|
| `case.p0`, `case.v0`, `case.dt` | Начальное положение, скорость и длительность шага |
| `case.horizon`, `case.reference`, `case.accel_reference` | Длина горизонта и два опорных массива формы `(H, 2)` |
| `case.robot_radius`, `case.margin`, `case.max_speed`, `case.max_accel` | Радиус, дополнительный запас, пределы скорости и ускорения по каждой оси |
| `case.position_weight`, `case.accel_weight` | Веса квадратичной стоимости |
| `case.epsilon`, `case.tolerances`, `case.deadline_ms` | Допустимый разрыв по стоимости, допуски `clearance`, `speed`, `accel` и бюджет в миллисекундах. Для численного решателя ε и допуски можно привести к `float`. |
| `case.obstacles` | У препятствия есть `name`, `radius`, `start`, `centers` и `normals`. Сосед может появиться или уйти внутри горизонта. У периодических копий совпадает имя, у стен `wall=True`. |

`emit` возвращает `feasible`, `gap_met` и `violations`. Пара нарушения указывает на элемент `case.collision_pieces()` и момент внутри интервала от 0 до 1. Элемент имеет вид `(obstacle, k, normal, center_start, center_end)`. При `center_end is None` проверяется один узел `k`. Статус `"infeasible"` означает заявление метода о несовместности. Для сборки задачи можно использовать общий `Model`. [Пример реализации](methods/adaptive_intervals/__init__.py) · [Модель](mpcbench/collision/model.py)

</details>

В многомодульном пакете используйте относительные импорты, например `from .solver import solve`. Поддерживаются также однофайловые методы (`methods/fast_mpc.py`) и внешние пакеты (`--plugin ../team/fast_mpc --method fast_mpc`).

### Отправить метод на общий прогон

Проверьте метод, отправьте ветку и откройте pull request в `main`.

```sh
uv run --locked python -m unittest discover -s tests -v
git add -- methods/fast_mpc
git commit -m "Add fast_mpc controller"
git push -u origin HEAD
```

Для однофайлового варианта укажите в `git add` путь `methods/fast_mpc.py`. Если нужны новые зависимости, добавьте их через `uv add` и включите в тот же коммит `pyproject.toml` и `uv.lock`. В описании pull request укажите, какую работу экономит метод, команду проверки и число сертификатов из общего числа попыток у вашего метода и эталона. Результаты запусков сохраняются локально в `results/`.

## Выбрать эксперимент

| Пресет | Назначение |
|---|---|
| `collision-smoke` | 4 задачи для проверки установки и подключения метода |
| `collision-dev` | 70 фиксированных локальных задач для отладки и подбора параметров |
| `collision-heldout` | 555 фиксированных локальных задач для сравнения с прежними измерениями |
| `collision-loop` | Те же 555 сцен, до трёх действий с обновлением прогнозов |
| `navigation-full` | 1 152 полные симуляции navground и 127 записей ACME. Каждый участник по очереди становится управляемым. По умолчанию используется replay с горизонтом до 32 шагов. |

В полном корпусе **38 284 375 метрических переходов на метод за повтор**. Для пяти методов из поставки это 191 421 875 вызовов. Для общей таблицы после слияния методов обновите `main` на одной машине и включите сравниваемые методы в одну команду. Следующая команда посчитает нагрузку для трёх повторов на всей записи GMU.

```sh
git switch main
git pull --ff-only
uv run --locked python -m mpcbench --experiment navigation-full --scenario acme-gmu-engr_elev_6 --method fast_mpc --epsilon 0.001 --deadline-ms 100 --repeat 3 --count
```

После добавления `fast_mpc` такой выбор даёт **15 258 попыток** вместе с эталоном. Для измерения замените `--count` на `--out results/elevator`. Если запуск прерван, повторите его исходную команду с тем же `--out` и флагом `--resume`. Статус доступен через `--status results/elevator`.

Список пресетов выводит `--list-experiments`. У выбранного пресета есть `--list-methods` и `--list-scenarios`. Для полного режима можно указать `--source`, `--family`, `--scenario`, а внутри записи — `--list-egos`. Например, `--scenario acme-gmu-engr_elev_6 --list-egos --frame 500` покажет участников с переходом в этом кадре. Полный набор расчётных архивов занимает 441,2 МБ. Для предварительной загрузки служит `--prepare`, для другого каталога кэша — `--corpus-dir`.

Собственный эксперимент задайте в `experiments/<имя>.toml`. Возьмите за основу `navigation-full.toml`, укажите методы, записи и число повторов и запускайте через `--experiment <имя>`. [Формат TOML](experiments/README.md) · [Полный корпус, калибровки и объём](experiments/data/navigation-full.md) · [Протокол локальных задач](experiments/data/collision/README.md)

## Сравнить результаты

В **replay** методы решают одну задачу с фиксированными состоянием, прогнозом, разделяющими нормалями и стоимостью. На `collision-dev` подберите настройки. До итогового замера зафиксируйте методы и правила остановки, список задач, ε, дедлайн и число повторов. Для проверки пользы адаптивного шага включите `promote-1` (та же схема без внутреннего решения) и `exchange`. Отдельно покажите редкие и плотные сближения. Полный корпус включает источники прежних dev- и heldout-окон. Для независимой проверки заранее отложите другие миры или записи.

Основной показатель при заданном дедлайне — **доля запланированных переходов, где метод завершился без ошибки и вовремя предъявил допустимый план с `U − L ≤ ε`**. Здесь `U` — стоимость проверенного плана, `L` — подтверждённая нижняя граница. В знаменатель входят также отказы, ошибки и задачи с доказанной несовместностью. Причины разбирайте отдельно по `outcome` и `case_status`. Для завершённого полного replay запрос к `results.sqlite3` даёт числитель и знаменатель по каждой записи и методу. Сверьте сумму `attempted` с планом `--count` для того же запуска.

```sql
SELECT recording, method, COUNT(*) AS attempted,
       SUM(CASE WHEN outcome = 'certified_gap' AND error IS NULL
                     AND first_gap_ms <= json_extract(data, '$.deadline_ms')
                THEN 1 ELSE 0 END) AS certified_by_deadline
FROM trials
WHERE mode = 'replay'
GROUP BY recording, method;
```

| Что сравнить | Где смотреть в полном прогоне |
|---|---|
| Задержка | `first_feasible_ms` — время до допустимого плана, `first_gap_ms` — до сертификата ε, `total_ms` — до возврата метода. Проверка кандидатов входит в замер. В `summary.csv` квантили p50/p95 времени до ε вычислены по успешным попыткам. Рядом с парным ускорением указывайте `paired_gap_trials` и общее `attempted`. |
| Работа решателя | `common_qps`, `common_socps` и `verification_qps` считают вызовы общего решателя. В `trials.data` есть время проверки `checker_ms` и время метода за вычетом проверки `method_ms_excluding_checker`. Внешний решатель учитывается по времени. |
| Зазор и движение | `projected_min_m` и `physical_min_m` описывают проверенный кандидат. В замкнутом контуре `actual_min_m` относится к исполненному шагу. В `episodes` смотрите исполненные шаги и причины остановки. К дедлайну выбирается лучший уже допустимый план, итоговые `U` и `L` могут быть получены позже. Полный режим использует записанное будущее соседей. |

Сопоставляйте методы на одной записи, участнике, сегменте, кадре и повторе. Для вывода о новых условиях агрегируйте по симуляционному миру или площадке ACME. Соседние кадры и виды одной встречи зависимы. В `groups.csv` собраны описательные результаты по этим группам. В `manifest.json` записаны ревизия, хеши кода и данных, версии библиотек, машина и параметры запуска. Для локальных пресетов отдельные попытки записаны в `trials.csv`, кандидаты — в `events.jsonl`. [Определения метрик и файлов](experiments/data/navigation-full.md#выходные-файлы) · [Проверки и контрольные измерения](docs/benchmark-review.md)

## Линейный MPC

Пресеты `smoke`, `dev` и `heldout` предназначены для линейного управления. В `methods/<имя>/__init__.py` экспортируйте `create_controller(model, rng)`. Возвращённый объект реализует `act(observation)`, получает `observation.state` и `observation.reference` и возвращает вектор управления или `mpcbench.api.Decision`. Команда `uv run --locked python -m mpcbench --experiment smoke --method every_other_step` сравнивает пример с эталоном `mpc-warm`. Подставьте имя своего контроллера для той же проверки. [Пример контроллера](methods/every_other_step/__init__.py) · [Модели, метрики и контракт](experiments/README.md) · [Выборка CAESAR и OSQP Control](experiments/data/README.md)
