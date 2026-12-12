# Работа с бенчмарком

Контроллеры добавляются в `methods/<имя>/`, конфигурации запуска — в `experiments/<имя>.toml`. Контракт плагина описан в methods/README.md, правила сравнения — в experiments/README.md. Для быстрой проверки используйте `uv run --locked python -m mpcbench --experiment smoke`.

После изменений можно запустить проверку ядра и тест подключения внешнего контроллера.

```sh
uv run --locked python -m unittest discover -s tests -v
```
