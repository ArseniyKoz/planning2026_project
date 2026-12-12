# Работа с бенчмарком

Методы добавляются в `methods/<имя>/`, конфигурации запуска — в `experiments/<имя>.toml`. Основной трек обхода препятствий использует `solve_collision(case, emit, rng)` и `--experiment collision-smoke`. Данные, метрики и условия статистического сравнения описаны в experiments/data/collision/README.md. Контракт линейного MPC и общий порядок работы приведены в methods/README.md.

После изменений можно запустить проверку ядра и тест подключения внешнего контроллера.

```sh
uv run --locked python -m unittest discover -s tests -v
```
