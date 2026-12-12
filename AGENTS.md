# Работа с бенчмарком

Методы добавляются в `methods/<имя>/`, конфигурации запуска — в `experiments/<имя>.toml`. Навигационные задачи используют `solve_collision(case, emit, rng)`. Быстрая проверка — `--experiment collision-smoke`. Полный корпус — `--experiment navigation-full`, объём можно узнать через `--count`. Протоколы приведены в experiments/data/navigation-full.md и experiments/data/collision/README.md. Контракт плагинов приведён в methods/README.md.

После изменений можно запустить проверку ядра и тест подключения внешнего контроллера.

```sh
uv run --locked python -m unittest discover -s tests -v
```
