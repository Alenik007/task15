# Матрица трассировки (требование → реализация → проверка → артефакт)

Источник требований: `docs/requirements.md`

> Примечание: по мере реализации заполняется ссылками на файлы/функции и тесты.

## FR — минимальные требования

| ID | Требование | Реализация (код) | Проверка (тест/чек) | Артефакт |
|---|---|---|---|---|
| FR-01 | ≥3 агента | `agents/optimist.py`, `agents/skeptic.py`, `agents/analyst.py` | ручной: запуск `main.py` | `output/debate_log.md` |
| FR-02 | уникальные system prompt | те же файлы (`system_message`) | ручной: просмотр промптов/логов | `output/debate_log.md` |
| FR-03 | GroupChat + GroupChatManager | `main.py` | ручной: успешный запуск | `output/debate_log.md` |
| FR-04 | порядок/раунды/завершение | `main.py` (раунды, max_round, termination) | ручной: нет зацикливания | `output/debate_log.md` |
| FR-05 | логичная структура, без цикла | `main.py` (структурный стартовый промпт, max_round) | ручной: дебаты заканчиваются | `output/debate_log.md` |
| FR-06 | выбор темы и запуск | `main.py` (CLI args) | ручной: `--topic` | `output/debate_log.md` |
| FR-07 | реакция, вопросы, защита позиции | промпты агентов + модерация | ручной: содержание диалога | `output/debate_log.md` |
| FR-08 | ≥3 раунда | `main.py` (параметр rounds>=3) | автоматич.: валидация аргументов | `output/debate_log.md` |
| FR-09 | сохранение логов | `main.py` (writer) | автоматич.: файл существует | `output/debate_log.md` |
| FR-10 | запуск из одного скрипта | `main.py` | ручной: `python main.py` | репозиторий |
| FR-11 | README | `README.md` | ручной: присутствует/полный | `README.md` |

## ER — расширенные требования

| ID | Требование | Реализация (код) | Проверка (тест/чек) | Артефакт |
|---|---|---|---|---|
| ER-01 | агент-модератор | `agents/moderator.py`, `main.py` флаг | ручной: модератор пишет итоги | `output/debate_log.md` |
| ER-02 | custom speaker_selection_method | `main.py` (функция выбора спикера) | unit: deterministic selection | `tests/test_speaker_selection.py` |
| ER-03 | разные LLM по агентам | `config/llm_config.py` + CLI | unit: сборка конфигов | `tests/test_llm_config.py` |
| ER-04 | структурированный вывод | `main.py` (summary JSON/MD) | ручной: файлы созданы | `output/debate_summary.json` |
| ER-05 | анализ убедительности | модератор/оценщик в конце | ручной: секция “оценка” | `output/debate_log.md` / `output/debate_summary.json` |

## NFR — качество и надёжность

| ID | Требование | Реализация (код) | Проверка (тест/чек) |
|---|---|---|---|
| NFR-01 | чистый код/структура | разнесение по `agents/`, `config/` | review/линтер (опционально) |
| NFR-02 | корректность | валидация параметров, sane defaults | unit + ручной smoke |
| NFR-03 | error handling | проверки env/провайдера/моделей | unit: ошибки/сообщения |
| NFR-04 | правильный выбор инструментов | AutoGen + OpenAI/Ollama compatible | manual: работает на обоих провайдерах |

## DEL — артефакты сдачи

| ID | Требование | Реализация | Проверка |
|---|---|---|---|
| DEL-01 | GitHub repo | вне кода (публикация) | ручной |
| DEL-02 | `debate_log.md` | генерация в `main.py` | файл содержит полный лог |
| DEL-03 | `README.md` | написать | ручной |
| DEL-04 | презентация | вне кода | ручной |

