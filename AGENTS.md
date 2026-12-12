# Работа с бенчмарком

Контракт плагина и команды запуска приведены в README.md. Для нового метода скопируйте methods/every_other_step/ в methods/<имя>/ и проверьте его через --plugin methods/<имя>. Порядок отправки через pull request и общего запуска через --methods-dir methods описан в methods/README.md. Если задача требует новый тестовый сценарий, используйте формат из PROTOCOL.md и передайте свой файл через --suite.

После изменений можно запустить проверку ядра и тест подключения внешнего контроллера.

```sh
uv run --locked python -m unittest discover -s tests -v
```
