# Куда отправлять методы

Каждый метод живёт в собственной папке, например `methods/fast_mpc/`. Имя папки станет именем метода в отчёте. В `__init__.py` экспортируйте `create_controller(model, rng)`. Возвращённый объект реализует `act(observation)`. Вспомогательные файлы держите рядом и импортируйте относительно пакета, например `from .solver import solve`. Для однофайлового метода подойдёт и `methods/fast_mpc.py`. [Пример метода](every_other_step/__init__.py) · [Интерфейс и метрики](../README.md)

## Участнику

1. После получения доступа клонируйте репозиторий и создайте ветку своего метода.

   ```sh
   git clone https://github.com/ArseniyKoz/planning2026_project.git
   cd planning2026_project
   git switch -c method/fast_mpc
   ```

2. Скопируйте папку `methods/every_other_step` в `methods/fast_mpc` и замените контроллер своим. Если методу нужна дополнительная библиотека, добавьте её через `uv add` и включите изменения `pyproject.toml` и `uv.lock` в тот же pull request.
3. Проверьте свой метод на коротком эпизоде рядом с обоими бейзлайнами.

   ```sh
   uv run --locked python -m mpcbench --plugin methods/fast_mpc --scenario cart-step-h8 --repeat 1
   ```

4. Сохраните изменения и отправьте ветку. На GitHub откройте pull request из этой ветки в `main`.

   ```sh
   git add -- methods/fast_mpc pyproject.toml uv.lock
   git commit -m "Add fast_mpc controller"
   git push -u origin HEAD
   ```

## Автору общего прогона

После слияния нужных pull request обновите ветку `main` на выбранной машине и запустите отложенный набор из корня клона.

```sh
git switch main
git pull --ff-only
uv run --locked python -m mpcbench --methods-dir methods --suite suites/external-heldout.json
```

Стенд найдёт все методы в каталоге, добавит `mpc-warm` и `mpc-cold` и выполнит сравнения последовательно. `results/<время>/summary.csv` содержит общую таблицу. В соседнем `manifest.json` сохраняются Git-коммит, список методов, хеши их Python-кода, параметры и сведения о машине.

Этот набор содержит 54 внешних сценария. Для короткой проверки прежний трёхсценарный набор доступен через `--suite suites/heldout.json`. [Источники и особенности внешнего набора](../suites/EXTERNAL.md)
