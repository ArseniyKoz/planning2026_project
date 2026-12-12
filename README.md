# MPC для обхода движущихся препятствий

Стенд измеряет, сколько времени требуется методу MPC, чтобы построить траекторию дискового робота с **проверенным зазором между узлами и заданной точностью по стоимости**. Полный эксперимент `navigation-full` содержит 1 152 полных симуляции из всех четырёх опубликованных конфигураций navground и 127 записей траекторий ACME из семи площадок. Сохраняются исходная частота, длительность и все участники. [Источники, охват и запуск полного режима](experiments/data/navigation-full.md)

## Первый запуск

Примите приглашение в приватный репозиторий и откройте ссылку под тем же аккаунтом GitHub. На компьютере нужны Git, GitHub CLI (`gh`) и `uv`. Следующие команды клонируют стенд и из корня запускают четыре коротких примера. Зависимости устанавливаются по `uv.lock`. Данные этих примеров уже есть в Git. [Git](https://git-scm.com/downloads) · [GitHub CLI](https://cli.github.com/) · [Установка uv](https://docs.astral.sh/uv/getting-started/installation/)

```sh
gh auth login --hostname github.com
gh repo clone ArseniyKoz/planning2026_project
cd planning2026_project
uv run --locked python -m mpcbench --experiment collision-smoke
```

В столбце `at epsilon` ожидайте 4/4 у `full-soc` и `adaptive_intervals`. У `nodes` ожидается 2/4. На двух сценах проверка обнаруживает нарушение зазора между узлами. Строка `Results` указывает каталог прогона.

### Один кадр из полного корпуса

Следующая команда автоматически скачивает проверенный архив GMU (6,93 МБ) из релиза этого репозитория. Она сравнивает `adaptive_intervals` с эталоном `full-soc` на одном и том же кадре. Выбранный участник `human5` имеет одного наблюдаемого соседа на горизонте из 32 шагов.

```sh
uv run --locked python -m mpcbench --experiment navigation-full --scenario acme-gmu-engr_elev_6 --ego human5 --frame 500 --method adaptive_intervals --out results/first-frame
```

Ожидайте две попытки и ноль ошибок. Откройте `results/first-frame/summary.csv` в табличном редакторе. У обоих методов `planned=1`, `attempted=1` и `at_gap=1`. Последнее означает, что независимая проверка подтвердила допустимость и требуемую точность стоимости. Столбец `p50_first_gap_ms` показывает медианное время до первого такого решения. Оно зависит от машины. Статус и число записанных попыток можно посмотреть из другого терминала во время работы или после окончания.

```sh
uv run --locked python -m mpcbench --status results/first-frame
```

### Выбор данных и методов

```sh
uv run --locked python -m mpcbench --list-experiments
uv run --locked python -m mpcbench --experiment navigation-full --list-methods
uv run --locked python -m mpcbench --experiment navigation-full --source acme --family gmu --list-scenarios
uv run --locked python -m mpcbench --experiment navigation-full --scenario acme-gmu-engr_elev_6 --list-egos --frame 500
uv run --locked python -m mpcbench --experiment navigation-full --count
```

Команда `--list-egos` читает выбранные записи и выводит ID участников, диапазоны кадров для решения и одиночные наблюдения. Без фильтра записей она читает весь корпус. С `--frame 500` в примере будут `human5` и `human6`. Каждый из них наблюдается и на кадре 501.

Полный `--count` работает по каталогу из Git. По умолчанию это 38 284 375 переходов на метод и повтор, пять методов и **191 421 875 вызовов replay**. Для оценки своего прогона добавьте к `--count` те же `--scenario`, `--method`, `--mode` и `--repeat`, которые планируете использовать. Для замкнутого контура выводится верхняя граница, поскольку контроллер может закончить сегмент раньше. При выборе отдельного участника или кадра стенд читает его запись.

Для предварительной загрузки добавьте `--prepare` к команде выбора записей. Например, `--experiment navigation-full --family gmu --prepare` скачивает один архив. Для всего корпуса нужны 441,2 МБ. Кэш по умолчанию находится в `results/navigation-corpus-v1`, другой диск задаёт `--corpus-dir`. После загрузки выбранные записи работают офлайн. [Полный протокол и команды](experiments/data/navigation-full.md)

Если GitHub сообщает об отсутствии доступа, проверьте `gh auth status` и доступ активного аккаунта к репозиторию. Если результат уже существует, для нового прогона укажите другой `--out`. Для продолжения полного прогона повторите его команду с прежними параметрами и добавьте `--resume`. При ошибке имени проверьте `--list-methods` или `--list-scenarios`. Для решения по кадру у выбранного эго должны быть положения в двух последовательных кадрах.

## Эксперименты

| Эксперимент | Состав | Что измеряет |
|---|---:|---|
| `navigation-full` | 1 279 миров и видов камер | Каждый участник, каждый доступный нативный переход и все наблюдаемые соседи. По умолчанию replay с горизонтом до 32 шагов |
| `collision-smoke` | 4 | Аналитический пример с нарушением между узлами и три сцены из dev |
| `collision-dev` | 70 | Отладка и выбор настроек на фиксированных MPC-подзадачах |
| `collision-heldout` | 555 | Сопоставимое с прежними результатами парное сравнение на коротких локальных окнах |
| `collision-loop` | те же 555 | До трёх последовательных решений с обновлением прогнозов, дедлайнами и проверкой исполненного движения |

Контрольные примеры ошибок, исправления и замеры производительности собраны в [независимом ревью бенчмарка](docs/benchmark-review.md).

Прежние 625 задач — специально построенные короткие окна (576 симуляционных и 49 реальных). В каждом учитывалось до пяти соседей. [Состав и протокол локальной выборки](experiments/data/collision/README.md)

Адаптивный метод можно сравнить с полной конической постановкой отдельно на реальных встречных движениях.

```sh
uv run --locked python -m mpcbench --experiment collision-heldout --source acme --encounter opposing --method adaptive_intervals
```

## Для команды

- Новый метод обхода экспортирует `solve_collision(case, emit, rng)` из `methods/<имя>/`. Он может предъявлять несколько кандидатов. Стенд самостоятельно проверяет каждый и учитывает затраченное время. [Пример метода](methods/adaptive_intervals/__init__.py) · [Инструкция участнику](methods/README.md)
- Новый эксперимент — TOML в `experiments/`. Команды `--list-experiments` и `--list-scenarios` помогают выбрать конфигурацию и входы. [Пример](experiments/collision-heldout.toml)
- Полный режим сохраняет решения в `results.sqlite3`, таблицу охвата и сводки по записям и группам. Для коротких окон доступны `trials.csv`, `summary.csv` и журнал кандидатов `events.jsonl`. [Результаты полного прогона](experiments/data/navigation-full.md) · [Результаты локальной выборки](experiments/data/collision/README.md)

## Общий линейный MPC

Именованные эксперименты `smoke`, `dev` и `heldout` предназначены для систем с покоординатными ограничениями, включая прежние 70 задач CAESAR и OSQP Control. У них свой интерфейс `create_controller(model, rng)` и свои метрики качества управления. [Протокол линейного MPC](experiments/README.md) · [Данные](experiments/data/README.md)

```sh
uv run --locked python -m unittest discover -s tests -v
```
