# Поиск по документам

Стенд индексирует PDF и DOCX и возвращает фрагменты с указанием страницы или раздела. Поиск сочетает близость эмбеддингов и совпадения по словам. При включённом Ollama стенд формирует ответ по найденным фрагментам.

[Отчёт](отчет.md) · [Схема](architecture.png) · [Исходник draw.io](architecture.drawio) · [Результаты запусков](evidence/)

## Запуск

Нужны Docker и Docker Compose. Команды выполняются из корня репозитория.

```bash
curl -fL https://imwerden.de/pdf/cechov_rasskazy_1886.pdf -o data/chekhov.pdf
docker compose up -d --build --wait
docker compose exec -T app python ingest.py
```

Демонстрационный набор состоит из сборника Чехова и учебного регламента `data/equipment-policy.docx`. Обложка и оглавление PDF пропускаются. В первом прогоне с этим набором создаётся 212 фрагментов. Повторная индексация пропускает файлы с неизменным содержимым. Модель эмбеддингов загружается при первом запуске и кэшируется в томе `models`.

```bash
docker compose exec -T app python search.py "Какое годовое жалованье обещали писцу?"
docker compose exec -T app python search.py --mode fts "IT-17"
docker compose exec -T app python evaluate.py
```

`search.py` возвращает до пяти фрагментов. Параметр `--mode` принимает `vector`, `fts` или `hybrid` (по умолчанию). `evaluate.py` сравнивает режимы на десяти запросах из `questions.json`. Метрики оценивают попадание нужной страницы или раздела в выдачу. [Вывод оценки](evidence/05-evaluation.txt)

## Ответ с Ollama

```bash
docker compose --profile llm up -d ollama
docker compose exec -T ollama ollama pull qwen2.5:1.5b
docker compose exec -T app python search.py --generate "Какой минимальный срок подачи заявки на ноутбук?"
```

Модель получает три верхних фрагмента. Ссылки в ответе можно сверить с адресами и текстом, которые выводит CLI.

## Устройство стенда

- `ingest.py` извлекает текст, разбивает его на фрагменты и сохраняет их с адресами источников.
- `embeddings.py` кодирует текст и запросы моделью multilingual-e5-small.
- `sql/init.sql` настраивает PostgreSQL и pgvector. HNSW используется для векторной ветки, GIN — для русскоязычного полнотекстового индекса.
- `search.py` объединяет ранги двух веток через Reciprocal Rank Fusion. Генерация включается флагом `--generate`.

Состояние контейнеров проверяется командой `docker compose ps`. Для остановки с сохранением данных используется `docker compose --profile llm down`. [Вывод docker ps](evidence/01-docker-ps.txt) · [Проверка индексов](evidence/03-db.txt)
