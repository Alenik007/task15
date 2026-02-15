from __future__ import annotations

import argparse
import datetime as dt
import inspect
import json
import os
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

try:
    from dotenv import load_dotenv  # type: ignore
except Exception:  # pragma: no cover
    def load_dotenv(*args: Any, **kwargs: Any) -> bool:  # type: ignore
        return False

from agents.analyst import create_analyst_agent
from agents.moderator import create_moderator_agent
from agents.optimist import create_optimist_agent
from agents.skeptic import create_skeptic_agent
from config.llm_config import LLMConfigError, ProviderConfig, build_llm_config, load_agent_provider_configs_from_env


DEFAULT_TOPIC = "Заменит ли ИИ программистов в ближайшие 10 лет?"


def _now_str() -> str:
    return dt.datetime.now().strftime("%H:%M:%S")


def log(msg: str) -> None:
    """Print a timestamped status line to the console."""
    print(f"[{_now_str()}] {msg}", flush=True)


def make_run_id() -> str:
    """Generate a unique run id from current timestamp: 20260212_153045."""
    return dt.datetime.now().strftime("%Y%m%d_%H%M%S")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Project 15 — Multi-agent debates with AutoGen")
    p.add_argument("--topic", type=str, default=DEFAULT_TOPIC, help="Тема дебатов")
    p.add_argument("--rounds", type=int, default=3, help="Минимум 3 раунда обмена мнениями")
    p.add_argument(
        "--with-moderator",
        action="store_true",
        help="Добавить агента-модератора (bonus)",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Сгенерировать пример лога оффлайн (без AutoGen/LLM). Полезно для репозитория/демо.",
    )

    p.add_argument(
        "--provider",
        choices=["openai", "ollama"],
        default="openai",
        help="Провайдер по умолчанию для агентов (если не задано через env AGENT_*)",
    )
    p.add_argument(
        "--model",
        type=str,
        default="gpt-4o-mini",
        help="Модель по умолчанию (OpenAI) или имя модели (Ollama)",
    )
    p.add_argument("--temperature", type=float, default=0.7, help="Температура генерации")
    p.add_argument(
        "--ollama-base-url",
        type=str,
        default=None,
        help="OpenAI-compatible endpoint Ollama, напр. http://localhost:11434/v1",
    )

    p.add_argument(
        "--out-dir",
        type=str,
        default="output",
        help="Папка для логов/результатов",
    )
    p.add_argument(
        "--log-name",
        type=str,
        default=None,
        help=(
            "Базовое имя файлов лога (без расширения). По умолчанию: debate_<YYYYMMDD_HHMMSS>. "
            "Пример: --log-name my_test  =>  output/my_test.md + output/my_test_summary.json"
        ),
    )
    return p.parse_args(argv)


def ensure_min_rounds(rounds: int) -> int:
    if rounds < 3:
        raise ValueError("--rounds must be >= 3 to satisfy FR-08.")
    return rounds


def is_termination_msg(msg: Dict[str, Any]) -> bool:
    content = (msg.get("content") or "").strip()
    return "DEBATE_END" in content


def _safe_mkdir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def build_debate_opening_prompt(topic: str, rounds: int, with_moderator: bool) -> str:
    moderator_line = (
        "- Елена (Модератор) подводит итог после каждого раунда и завершает дебаты.\n"
        if with_moderator
        else ""
    )
    return f"""\
Тема дебатов: «{topic}»

Участники дебатов:
1. Алексей — Техно-оптимист (защищает прогрессивную позицию)
2. Марина — Скептик (указывает на риски и проблемы)
3. Дмитрий — Финансовый аналитик (анализирует экономику и цифры)
{"4. Елена — Модератор (подводит итоги раундов)" if with_moderator else ""}

Правила:
- Всего минимум {rounds} раунд(а/ов) обмена мнениями.
- КАЖДЫЙ участник (Алексей, Марина, Дмитрий) ОБЯЗАН высказаться в КАЖДОМ раунде.
- Каждый участник говорит ТОЛЬКО от своего лица. Запрещено писать реплики за других.
- Раунд 1: открывающие тезисы (позиция + 2–3 аргумента).
- Раунд 2: контраргументы, ответы на оппонентов, 1–2 уточняющих вопроса.
- Раунд 3: финальные реплики + выводы/рекомендации.
{moderator_line}- Пишите по-русски.
- Не зацикливайтесь: отвечайте по существу и двигайтесь к выводу.
"""


def speaker_selection_method_factory(
    *,
    agents_in_order: List[Any],
    with_moderator: bool,
) -> Any:
    """
    ER-02: Custom speaker selection.

    Behavior:
    - Base: round-robin through non-moderator agents.
    - If moderator enabled, moderator gets a turn after each full cycle (\"end of round\").
    - Avoid same speaker twice in a row when possible.
    """
    non_mod = [a for a in agents_in_order if getattr(a, "name", "") != "Moderator"]
    moderator = next((a for a in agents_in_order if getattr(a, "name", "") == "Moderator"), None)

    state = {"i": 0, "cycle": 0}  # i over non_mod, cycle count

    def pick_next(last_speaker: Any, groupchat: Any) -> Any:
        """
        Custom speaker selection for AutoGen GroupChat.
        Signature: (last_speaker: Agent, groupchat: GroupChat) -> Agent
        """
        last_name = getattr(last_speaker, "name", None)

        # If moderator is enabled, insert moderator after each full cycle.
        if with_moderator and moderator is not None and state["cycle"] > 0 and state["i"] == 0:
            if last_name != getattr(moderator, "name", None):
                return moderator

        # Pick next non-moderator via round-robin
        for _ in range(len(non_mod) + 1):
            agent = non_mod[state["i"]]
            state["i"] = (state["i"] + 1) % len(non_mod)
            if state["i"] == 0:
                state["cycle"] += 1
            if getattr(agent, "name", None) != last_name:
                return agent

        return non_mod[0]

    return pick_next


def messages_to_markdown(messages: List[Dict[str, Any]], meta: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append("# Debate log\n")
    lines.append("## Metadata\n")
    lines.append("```json")
    lines.append(json.dumps(meta, ensure_ascii=False, indent=2))
    lines.append("```\n")
    lines.append("## Conversation\n")
    for m in messages:
        name = m.get("name") or m.get("role") or "Unknown"
        content = (m.get("content") or "").strip()
        lines.append(f"### {name}\n")
        lines.append(content)
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def build_structured_summary(messages: List[Dict[str, Any]], topic: str, participants: List[str]) -> Dict[str, Any]:
    """
    ER-04: structured output. We keep it deterministic and lightweight:
    - store raw messages
    - provide a simple heuristic extraction of final moderator conclusion if present
    """
    moderator_final = None
    for m in reversed(messages):
        if (m.get("name") == "Moderator") and (m.get("content") or "").strip():
            moderator_final = m.get("content").strip()
            break

    return {
        "topic": topic,
        "participants": participants,
        "message_count": len(messages),
        "moderator_final": moderator_final,
        "messages": [
            {"name": (m.get("name") or m.get("role") or "Unknown"), "content": (m.get("content") or "")}
            for m in messages
        ],
    }


def generate_dry_run_messages(topic: str, rounds: int, with_moderator: bool) -> List[Dict[str, Any]]:
    """
    Offline generator: produces a plausible 3-round debate without calling any LLM.
    This exists so the repository can contain a full `output/debate_log.md` even
    when API access isn't available. Real mode still uses AutoGen GroupChat.
    """
    rounds = ensure_min_rounds(rounds)
    msgs: List[Dict[str, Any]] = []
    msgs.append({"name": "User", "content": build_debate_opening_prompt(topic, rounds, with_moderator)})

    def say(name: str, text: str) -> None:
        msgs.append({"name": name, "content": text.strip()})

    # Round 1
    say(
        "Optimist",
        """**Алексей (Техно-оптимист) — Раунд 1 (открытие)**

Я считаю, что ИИ **не заменит** программистов целиком за 10 лет, но радикально повысит продуктивность.
1) ИИ уже автоматизирует рутину (шаблонный код, тесты, миграции), освобождая время на архитектуру и продукт.
2) История: новые инструменты (компиляторы, фреймворки) не «убивали» профессию, а смещали фокус на более высокий уровень.
3) Критично остаются постановка задач, ответственность, интеграция в контекст бизнеса.
Марина, какие 2–3 риска ты считаешь блокирующими именно на горизонте 10 лет?""",
    )
    say(
        "Skeptic",
        """**Марина (Скептик) — Раунд 1 (открытие)**

Риск замещения выше, чем кажется: часть рынка может исчезнуть.
1) Компании будут оптимизировать затраты: если 1 инженер с ИИ делает работу 3–5, спрос на джунов может сильно просесть.
2) Ошибки ИИ в коде трудно ловить: уязвимости, галлюцинации, юридические риски.
3) Зависимость от провайдера и данных: приватность, утечки, compliance.
Алексей, как ты предлагаешь измерять и контролировать качество кода, генерируемого ИИ, в продакшене?""",
    )
    say(
        "Analyst",
        """**Дмитрий (Финансовый аналитик) — Раунд 1 (открытие)**

С точки зрения ROI вопрос не «заменит/не заменит», а «какую долю функций можно удешевить».
1) ROI возможен через сокращение time-to-market и снижение стоимости поддержки.
2) Но TCO включает: лицензии, интеграцию, обучение, контроль качества, безопасность.
3) На горизонте 10 лет вероятен сдвиг структуры рынка: меньше простых задач, больше требований к системному мышлению.
Алексей, Марина — какие KPI вы бы выбрали для пилота (скорость, дефекты, безопасность, стоимость)?""",
    )
    if with_moderator:
        say(
            "Moderator",
            """**Елена (Модератор) — Итог раунда 1**

- Алексей: ИИ усилит инженеров, но не заменит полностью; ключ — контекст и ответственность.
- Марина: возможно сокращение спроса на часть ролей, особенно джунов; риски качества/безопасности.
- Дмитрий: важно считать ROI/TCO и измерять эффект через KPI.
Переходим к контраргументам (раунд 2).""",
        )

    # Round 2
    say(
        "Optimist",
        """**Алексей (Техно-оптимист) — Раунд 2 (контраргументы)**

Сокращение рутины ≠ исчезновение профессии: вырастет спрос на инженеров, которые управляют сложностью.
Качество контролируется процессом: code review + статанализ + тесты + безопасные политики генерации.
Командам нужна инженерия требований и интеграция — ИИ без контекста ломает больше, чем чинит.
Дмитрий, KPI — lead time, частота деплоя, rate дефектов, security findings, стоимость инцидентов.
Дмитрий, где граница, когда рост производительности «съедается» ростом контроля и рисков?""",
    )
    say(
        "Skeptic",
        """**Марина (Скептик) — Раунд 2 (контраргументы)**

Процессы помогают, но они же увеличивают стоимость и время — это и есть скрытый TCO.
Галлюцинации в коде опасны тем, что выглядят правдоподобно: нужен опыт для проверки, значит джунам сложнее войти.
Риски регуляторики будут расти: особенно в финтехе/медицине/авто.
Алексей, ты описал идеальную инженерную культуру — а что делать компаниям без неё?
Дмитрий, какие категории задач реально можно автоматизировать безопасно уже сейчас?""",
    )
    say(
        "Analyst",
        """**Дмитрий (Финансовый аналитик) — Раунд 2 (контраргументы)**

Граница ROI там, где контроль качества/безопасности требует больше человеко-часов, чем экономит генерация.
Хороший подход: пилот на низкорисковых задачах (внутренние инструменты, прототипы), затем расширение при стабильных метриках.
Автоматизировать безопаснее всего: шаблонные CRUD-слои, тестовые кейсы, документацию, миграции.
Для регуляторных доменов нужна трассировка и аудит: кто/что сгенерировал и как проверили.
Елена, какие критерии убедительности используем в финальной оценке?""",
    )
    if with_moderator:
        say(
            "Moderator",
            """**Елена (Модератор) — Итог раунда 2**

- Спор сместился к TCO: контроль качества и безопасность могут нивелировать выгоду.
- Марина подчёркивает: вход в профессию усложняется, риски регуляторики растут.
- Дмитрий предлагает поэтапный пилот и сегментацию задач по риску.
Раунд 3: финальные выводы и рекомендации.""",
        )

    # Round 3
    say(
        "Optimist",
        """**Алексей (Техно-оптимист) — Раунд 3 (финал)**

Прогноз: профессия трансформируется, но не исчезнет; «инженер + ИИ» станет стандартом.
Рекомендация компаниям: внедрять ИИ через платформенный подход (политики, тесты, безопасные песочницы), а не хаотично.
Инженерам: развивать системный дизайн, продуктовые навыки, безопасность и работу с требованиями.
Итог: ИИ заменит часть задач, но усилит ценность тех, кто может отвечать за результат.""",
    )
    say(
        "Skeptic",
        """**Марина (Скептик) — Раунд 3 (финал)**

Я ожидаю значимое вытеснение простых ролей и перераспределение рынка.
Чтобы не проиграть, компаниям нужно: governance, обучение, контроль доступа к данным, юридические рамки.
Опасность — переоценка ИИ и падение качества: лучше медленнее, но с верификацией.
Итог: не «заменит ли», а «кого и при каких условиях» — и эти условия нужно управлять.""",
    )
    say(
        "Analyst",
        """**Дмитрий (Финансовый аналитик) — Раунд 3 (финал)**

Я бы принял решение через цифры:
- KPI: lead time, дефекты, стоимость, инциденты безопасности.
- Пилот 4–6 недель на низком риске, затем расширение по результатам.
- Модель затрат: лицензии + интеграция + ревью + безопасность.
Итог: экономически целесообразно внедрять, если метрики устойчиво улучшаются и риски контролируемы.""",
    )

    if with_moderator:
        say(
            "Moderator",
            """**Елена (Модератор) — Финальное заключение**

- Консенсус: ИИ заметно изменит работу программистов и повысит продуктивность, но качество/безопасность станут критичнее.
- Разногласие: масштаб вытеснения ролей (особенно джунов) и скорость изменений.
Оценка убедительности: наиболее убедителен Дмитрий (Финансовый аналитик) — он переводил позиции в KPI/ROI/TCO и предложил проверяемый план пилота.
Рекомендация: внедрять ИИ поэтапно, измерять эффект и строить инженерные контуры контроля.
DEBATE_END""",
        )
    else:
        say("User", "DEBATE_END")

    return msgs


def _resolve_log_paths(out_dir: Path, log_name: Optional[str]) -> Dict[str, Path]:
    """Build output file paths. Each run gets unique names by default."""
    base = log_name if log_name else f"debate_{make_run_id()}"
    return {
        "log": out_dir / f"{base}.md",
        "summary": out_dir / f"{base}_summary.json",
    }


def run() -> int:
    load_dotenv()
    args = parse_args()

    # --- Validate inputs ---
    try:
        rounds = ensure_min_rounds(int(args.rounds))
    except Exception as e:
        print(f"ERROR: {e}")
        return 2

    topic = (args.topic or "").strip()
    if not topic:
        print("ERROR: --topic must be non-empty.")
        return 2

    out_dir = Path(args.out_dir)
    _safe_mkdir(out_dir)
    paths = _resolve_log_paths(out_dir, args.log_name)

    # --- Header ---
    print()
    log("=== Мультиагентные дебаты с AutoGen ===")
    log(f"Тема: «{topic}»")
    log(f"Раундов: {rounds} | Модератор: {'да' if args.with_moderator else 'нет'}")
    log(f"Режим: {'dry-run (оффлайн)' if args.dry_run else 'LLM (' + args.provider + ' / ' + args.model + ')'}")
    log(f"Файл лога:    {paths['log']}")
    log(f"Файл summary: {paths['summary']}")
    print()

    # ------------------------------------------------------------------
    # DRY-RUN
    # ------------------------------------------------------------------
    if args.dry_run:
        log("Генерация оффлайн-лога...")
        participants = ["Optimist", "Skeptic", "Analyst"] + (["Moderator"] if args.with_moderator else [])
        ts = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        meta = {
            "timestamp_utc": ts,
            "topic": topic,
            "rounds_min": rounds,
            "with_moderator": bool(args.with_moderator),
            "participants": participants,
            "mode": "dry-run",
        }
        messages = generate_dry_run_messages(topic=topic, rounds=rounds, with_moderator=bool(args.with_moderator))

        for m in messages:
            name = m.get("name", "?")
            preview = (m.get("content") or "")[:80].replace("\n", " ")
            log(f"  [{name}] {preview}...")

        paths["log"].write_text(messages_to_markdown(messages, meta=meta), encoding="utf-8")
        paths["summary"].write_text(
            json.dumps(build_structured_summary(messages, topic=topic, participants=participants), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print()
        log(f"Лог записан:    {paths['log']}")
        log(f"Summary записан: {paths['summary']}")
        log(f"Сообщений: {len(messages)}")
        log("Готово!")
        return 0

    # ------------------------------------------------------------------
    # LLM MODE
    # ------------------------------------------------------------------
    # Build default provider config
    default_cfg = ProviderConfig(
        provider=args.provider,
        model=args.model,
        temperature=float(args.temperature),
        base_url=args.ollama_base_url,
        api_key=None,
    )

    log("Загрузка конфигурации LLM...")
    try:
        per_agent = load_agent_provider_configs_from_env()
        optimist_cfg = per_agent.get("optimist", default_cfg)
        skeptic_cfg = per_agent.get("skeptic", default_cfg)
        analyst_cfg = per_agent.get("analyst", default_cfg)
        moderator_cfg = per_agent.get("moderator", default_cfg)

        optimist_llm = build_llm_config(optimist_cfg)
        skeptic_llm = build_llm_config(skeptic_cfg)
        analyst_llm = build_llm_config(analyst_cfg)
        moderator_llm = build_llm_config(moderator_cfg)
    except LLMConfigError as e:
        print(f"ERROR: LLM config: {e}")
        print(
            "Hint: set OPENAI_API_KEY for provider=openai, or use provider=ollama and run Ollama locally.\n"
            "      For per-agent configs, set AGENT_OPTIMIST / AGENT_SKEPTIC / AGENT_ANALYST / AGENT_MODERATOR env vars."
        )
        return 2
    log("  Конфигурация OK.")

    log("Импорт AutoGen...")
    try:
        from autogen import GroupChat, GroupChatManager, UserProxyAgent
    except Exception as e:
        print("ERROR: AutoGen is not installed. Run: pip install -r requirements.txt")
        print(f"Details: {e}")
        return 2
    log("  AutoGen OK.")

    # Create agents
    log("Создание агентов...")
    optimist = create_optimist_agent(llm_config=optimist_llm)
    log("  + Optimist (Техно-оптимист)")
    skeptic = create_skeptic_agent(llm_config=skeptic_llm)
    log("  + Skeptic (Скептик)")
    analyst = create_analyst_agent(llm_config=analyst_llm)
    log("  + Analyst (Финансовый аналитик)")

    agents: List[Any] = [optimist, skeptic, analyst]
    if args.with_moderator:
        agents.append(create_moderator_agent(llm_config=moderator_llm))
        log("  + Moderator (Модератор)")

    user = UserProxyAgent(
        name="User",
        system_message="Ты запускаешь дебаты и не участвуешь в аргументации.",
        human_input_mode="NEVER",
        code_execution_config=False,
    )

    max_round = max(12, rounds * max(3, len(agents)) + (3 if args.with_moderator else 0))
    log(f"GroupChat: {len(agents)} агентов, max_round={max_round}")

    groupchat_kwargs: Dict[str, Any] = {
        "agents": agents,
        "messages": [],
        "max_round": max_round,
    }

    # ER-02: custom speaker selection
    pick_next = speaker_selection_method_factory(agents_in_order=agents, with_moderator=bool(args.with_moderator))
    speaker_selection_enabled = False
    speaker_selection_attach_mode: Optional[str] = None

    try:
        sig = inspect.signature(GroupChat)  # type: ignore[arg-type]
        if "speaker_selection_method" in sig.parameters:
            groupchat = GroupChat(**groupchat_kwargs, speaker_selection_method=pick_next)
            speaker_selection_enabled = True
            speaker_selection_attach_mode = "constructor"
        else:
            groupchat = GroupChat(**groupchat_kwargs)
    except Exception:
        try:
            groupchat = GroupChat(**groupchat_kwargs, speaker_selection_method=pick_next)
            speaker_selection_enabled = True
            speaker_selection_attach_mode = "constructor"
        except TypeError:
            groupchat = GroupChat(**groupchat_kwargs)

    manager = GroupChatManager(groupchat=groupchat, is_termination_msg=is_termination_msg)

    if hasattr(groupchat, "speaker_selection_method"):
        try:
            setattr(groupchat, "speaker_selection_method", pick_next)
            speaker_selection_enabled = True
            speaker_selection_attach_mode = speaker_selection_attach_mode or "attribute_groupchat"
        except Exception:
            pass
    elif hasattr(manager, "speaker_selection_method"):
        try:
            setattr(manager, "speaker_selection_method", pick_next)
            speaker_selection_enabled = True
            speaker_selection_attach_mode = speaker_selection_attach_mode or "attribute_manager"
        except Exception:
            pass

    if speaker_selection_enabled:
        log(f"  Кастомный выбор спикера: включён ({speaker_selection_attach_mode})")
    else:
        log("  Кастомный выбор спикера: не удалось подключить (будет дефолтный AutoGen)")

    # Run the debate
    log("Запуск дебатов...")
    print()
    opening = build_debate_opening_prompt(topic=topic, rounds=rounds, with_moderator=bool(args.with_moderator))
    user.initiate_chat(manager, message=opening)
    print()

    n_messages = len(groupchat.messages)
    log(f"Дебаты завершены. Сообщений: {n_messages}")

    # Persist outputs
    log("Сохранение результатов...")
    ts = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    participants = [getattr(a, "name", "Unknown") for a in agents]
    meta = {
        "timestamp_utc": ts,
        "topic": topic,
        "rounds_min": rounds,
        "with_moderator": bool(args.with_moderator),
        "participants": participants,
        "llm_default": asdict(default_cfg),
        "llm_per_agent": {k: asdict(v) for k, v in load_agent_provider_configs_from_env().items()},
        "max_round": max_round,
        "speaker_selection_custom_enabled": speaker_selection_enabled,
        "speaker_selection_attach_mode": speaker_selection_attach_mode,
    }

    paths["log"].write_text(messages_to_markdown(groupchat.messages, meta=meta), encoding="utf-8")
    paths["summary"].write_text(
        json.dumps(build_structured_summary(groupchat.messages, topic=topic, participants=participants), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    log(f"Лог записан:    {paths['log']}")
    log(f"Summary записан: {paths['summary']}")
    log("Готово!")
    return 0


if __name__ == "__main__":
    raise SystemExit(run())

