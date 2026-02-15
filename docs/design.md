# Дизайн проекта (строго по `docs/requirements.md`)

## Компоненты
- **Агенты** (`agents/*.py`):
  - `OptimistAgent` (Техно-оптимист)
  - `SkepticAgent` (Скептик)
  - `AnalystAgent` (Финансовый аналитик)
  - `ModeratorAgent` (бонус, ER-01)
- **Конфигурация LLM** (`config/llm_config.py`):
  - сборка `llm_config` для AutoGen
  - возможность разных моделей/провайдеров для разных агентов (ER-03)
- **Оркестрация дебатов** (`main.py`):
  - создание `GroupChat` и `GroupChatManager` (FR-03)
  - контроль раундов, очередности и завершения (FR-04, FR-05, FR-08)
  - (бонус) `speaker_selection_method` (ER-02)
- **Вывод** (`output/`):
  - `debate_log.md` (FR-09, DEL-02)
  - `debate_summary.json` (ER-04)

## Поток выполнения

```mermaid
flowchart TD
  start([Start]) --> parseArgs[Parse_CLI_Args]
  parseArgs --> loadConfig[Build_LLM_Configs]
  loadConfig --> createAgents[Create_Agents]
  createAgents --> groupChat[Init_GroupChat]
  groupChat --> manager[Init_GroupChatManager]
  manager --> kickOff[Kickoff_Message_With_Structure]
  kickOff --> debate[Debate_Rounds]
  debate --> writeLog[Write_output/debate_log.md]
  writeLog --> writeSummary[Write_output/debate_summary.json]
  writeSummary --> endNode([End])
```

## Структура дебатов (FR-05, FR-08)
Мы принудительно задаём структуру через стартовое сообщение (инструкции группе):
- **Раунд 1**: открывающие тезисы (позиция + 2–3 аргумента)
- **Раунд 2**: ответы/контраргументы + уточняющие вопросы
- **Раунд 3**: финальные реплики + выводы
- (если включён модератор) промежуточный итог после каждого раунда и финальное заключение (ER-01, ER-05)

## Завершение дискуссии (FR-04, FR-05)
- Ограничение сверху: `max_round` в `GroupChat` (предотвращает зацикливание).
- Семантическое завершение: модератор в финале добавляет маркер `DEBATE_END`, а менеджер чата распознаёт его как условие остановки.

## Выбор следующего спикера (ER-02)
Кастомная функция выбора спикера использует:
- жёсткую ротацию ролей (базовый round-robin),
- приоритет модератора в конце каждого раунда,
- защиту от повторов (не выбирать того же агента дважды подряд, если есть альтернативы).

## Структурированный вывод (ER-04)
После дебатов формируем:
- `output/debate_log.md` — полный лог;
- `output/debate_summary.json` — структура: тема, участники, ключевые аргументы по агентам, итоги, расхождения, оценка убедительности.

