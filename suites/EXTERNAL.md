# Внешние задачи MPC

В репозитории сохранены 70 задач из двух открытых бенчмарков. Команда получает готовые матрицы, начальные состояния, ограничения, цели и одинаковые входы для replay. Стандартному запуску достаточно зависимостей из `uv.lock`.

| Набор | Именованные варианты CAESAR | Экземпляры OSQP Control | Всего сценариев | Эпизодов на метод при двух режимах и трёх повторах |
|---|---:|---:|---:|---:|
| [external-dev.json](external-dev.json) | 6 | 10 | 16 | 96 |
| [external-heldout.json](external-heldout.json) | 14 | 40 | 54 | 324 |

Каждый эпизод содержит 20 управляющих шагов. В полном отложенном прогоне запланировано до 6 480 шагов на метод. При досрочном отказе в отчёте видны ожидаемое и выполненное число шагов.

## Запуск

```sh
uv run --locked python -m mpcbench --methods-dir methods --suite suites/external-heldout.json
```

Для первого испытания добавьте `--repeat 1`. Ключ `--source caesar` или `--source osqp-control` выбирает один источник, `--scenario caesar-robotArm-v1` — конкретный вариант. Оба бейзлайна используют общие настройки OSQP. Трудные задачи включены в отчёт наравне с остальными. Если решатель исчерпал лимит итераций и эпизод завершился досрочно, CLI сохранит отчёт и вернёт код 1. Время ускорения доступно только для завершённых пар.

**Проверка комплекта.** На Windows с OSQP 1.1.3, обоими бейзлайнами и примером `every_other_step` из 288 эпизодов dev завершились 288, из 972 эпизодов heldout — 882. Все 720 отложенных эпизодов OSQP Control завершились. В CAESAR лимит в 10 000 итераций был достигнут на springMass v1, doubleInvertedPendulum v3 и tripleInvertedPendulum v1–v3. Варианты robotArm v1–v2 завершились с выходами за численный допуск ограничений. Столбцы `complete` и `within_limits` позволяют отдельно посчитать эти исходы. Это результаты проверки конкретной конфигурации решателя.

## Какие задачи вошли

**OSQP Control.** Вызван исходный класс авторов `ControlExample(nx, seed)`. Он выдаёт A, B, диагональные Q и R, полную терминальную матрицу QN, ограничения, горизонт 10 и начальное состояние. Из сетки авторов взяты пять размерностей состояния — 10, 16, 20, 26 и 34. Для каждой использованы все десять номеров экземпляров из исходного скрипта. Это 50 воспроизводимых экземпляров опубликованного генератора. В dev вошли seed 0 и 1, в heldout — 2–9. Сами снимки зафиксированы в JSON, что устраняет зависимость обычного прогона от версии генератора случайных чисел. В исходной задаче время дискретно и физический период не задан. Здесь `dt=1` обозначает один такт модели. Для анализа дедлайнов по OSQP задайте бюджет целевой машины через `--deadline-ms`. [Генератор](https://github.com/osqp/osqp_benchmarks/blob/5c79e870c4bd697383f66f5dff26aea29dc1ebfa/problem_classes/control.py) · [Сетка размеров и экземпляров](https://github.com/osqp/osqp_benchmarks/blob/5c79e870c4bd697383f66f5dff26aea29dc1ebfa/run_benchmark_problems.py)

**CAESAR MPC.** Взяты исходные именованные варианты, для которых динамика линейна, ограничения можно выразить покоординатными границами, а на рассматриваемом участке задание постоянно. Сохранены исходные начальные состояния, параметры, горизонт, выходные веса и терминальная цель. Непрерывные линейные модели дискретизированы с удержанием управления, как в исходном MATLAB-коде. У маятников выходная стоимость переведена в координаты состояния через `Cᵀ Q C`. У вариантов с Riccati-весами использовано решение дискретного уравнения Риккати. Стадийные границы действуют на узлах от 0 до H−1, терминальные условия и цель задаются отдельно. У выбранных вариантов отдельная терминальная область свободна. [Коллекция CAESAR](https://github.com/ferreau/mpcBenchmarking/tree/5c1e104973a6e19cfc8384665a7eb69f52ee74f7/benchmarks) · [Опубликованная постановка](https://cdn.syscop.de/publications/Kouzoupis2015a.pdf)

| Семейство и исходный файл | Варианты | Набор | Горизонты |
|---|---|---|---|
| [Шар на пластине](https://github.com/ferreau/mpcBenchmarking/blob/5c1e104973a6e19cfc8384665a7eb69f52ee74f7/benchmarks/Benchmark_ballOnPlate.m) | 1–4 | dev | 15, 25 |
| [Пример FORCES](https://github.com/ferreau/mpcBenchmarking/blob/5c1e104973a6e19cfc8384665a7eb69f52ee74f7/benchmarks/Benchmark_forcesExample.m) | 1, 2 | dev | 9 |
| [Пружины и массы](https://github.com/ferreau/mpcBenchmarking/blob/5c1e104973a6e19cfc8384665a7eb69f52ee74f7/benchmarks/Benchmark_springMass.m) | 1–4 | heldout | 20, 40, 200 |
| [Двухзвенный манипулятор](https://github.com/ferreau/mpcBenchmarking/blob/5c1e104973a6e19cfc8384665a7eb69f52ee74f7/benchmarks/Benchmark_robotArm.m) | 1, 2 | heldout | 5, 20 |
| [Двойной перевёрнутый маятник](https://github.com/ferreau/mpcBenchmarking/blob/5c1e104973a6e19cfc8384665a7eb69f52ee74f7/benchmarks/Benchmark_doubleInvertedPendulum.m) | 1–3 | heldout | 10 |
| [Тройной перевёрнутый маятник](https://github.com/ferreau/mpcBenchmarking/blob/5c1e104973a6e19cfc8384665a7eb69f52ee74f7/benchmarks/Benchmark_tripleInvertedPendulum.m) | 1–3 | heldout | 30 |
| [Квадрокоптер, задание высоты](https://github.com/ferreau/mpcBenchmarking/blob/5c1e104973a6e19cfc8384665a7eb69f52ee74f7/benchmarks/Benchmark_quadcopter.m) | 2, 3 | heldout | 20, 50 |

## Что добавлено для общего прогона

Разбиение на dev и heldout, длина эпизода 20 шагов и записанные траектории — часть этого проекта. Все варианты одного семейства CAESAR находятся в одном наборе. В OSQP оба набора охватывают одинаковые размерности с разными номерами экземпляров. Срез предназначен для сравнения вычислительных затрат на начальном участке управления. Долгосрочную устойчивость нужно оценивать на более длинных траекториях.

Для replay один раз рассчитана траектория номинального MPC без внешнего возмущения. Эталонный расчёт использует Clarabel. Для OSQP он решает опубликованный авторами объект CVXPY, для CAESAR — независимую запись исходных ограничений и стоимости в CVXPY. В JSON сохранены состояния, первые действия и значения цели на каждом шаге. В замкнутом контуре каждое управление возвращает испытуемый метод.

На replay при предъявлении плана файл `steps.jsonl` содержит `replay_reference_plan_cost` и, для допустимого плана, `plan_cost_minus_reference`. Это разница с независимым численным решением. При изменении горизонта меняется задача, поэтому эти поля заполняются только для исходного горизонта. Парное ускорение в `episodes.csv` по-прежнему измеряется относительно `mpc-warm`. Источник и семейство также записаны в CSV, а исходные идентификаторы и ревизии — в манифесте.

## Происхождение и пересборка

Данные OSQP распространяются с [Apache License 2.0](licenses/OSQP-Apache-2.0.txt). Источник CAESAR разработан в ABB Corporate Research, авторы — Joachim Ferreau, Helfried Peyrl, Dimitris Kouzoupis и Andrea Zanelli. Производные определения CAESAR в [адаптере](../tools/caesar_cases.py) и соответствующие данные распространяются с [Eclipse Public License 1.0](licenses/CAESAR-EPL-1.0.txt).

Для пересборки из корня проекта нужны два исходных checkout и дополнительные зависимости только для расчёта эталонов.

```sh
git clone https://github.com/osqp/osqp_benchmarks.git ../osqp_benchmarks
git -C ../osqp_benchmarks checkout --detach 5c79e870c4bd697383f66f5dff26aea29dc1ebfa
git clone https://github.com/ferreau/mpcBenchmarking.git ../mpcBenchmarking
git -C ../mpcBenchmarking checkout --detach 5c1e104973a6e19cfc8384665a7eb69f52ee74f7
uv run --locked --with cvxpy==1.7.5 --with clarabel==0.11.1 python tools/build_external_suites.py --osqp-source ../osqp_benchmarks --caesar-source ../mpcBenchmarking --out results/regenerated-suites
```

Генератор проверяет ревизии и использованные исходные файлы. Версии численных библиотек записаны в `provenance.build_packages`. Для командного сравнения используйте сохранённый набор с одинаковым `suite_sha256`, поскольку при пересчёте на другой сборке BLAS возможны различия округления.
