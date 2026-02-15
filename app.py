"""
Web application for Project 15 — Multi-agent Debates with AutoGen.

FastAPI backend serving a single-page HTML frontend.
Supports both dry-run (offline) and real LLM-powered debates.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import traceback
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

try:
    from dotenv import load_dotenv  # type: ignore

    load_dotenv()
except Exception:
    pass

from agents import AGENT_PROFILES
from agents.analyst import create_analyst_agent
from agents.moderator import create_moderator_agent
from agents.optimist import create_optimist_agent
from agents.skeptic import create_skeptic_agent
from config.llm_config import LLMConfigError, ProviderConfig, build_llm_config, load_agent_provider_configs_from_env
from main import (
    build_debate_opening_prompt,
    build_structured_summary,
    ensure_min_rounds,
    generate_dry_run_messages,
    is_termination_msg,
    messages_to_markdown,
    speaker_selection_method_factory,
)

_startup_port: int = 8000  # set from __main__ before uvicorn starts


@asynccontextmanager
async def lifespan(application: FastAPI) -> AsyncGenerator[None, None]:
    """Print a clear banner when the server is ready."""
    print(flush=True)
    print("=" * 60, flush=True)
    print("  ⚡ Мультиагентные дебаты с AutoGen — Веб-приложение", flush=True)
    print("=" * 60, flush=True)
    print(flush=True)
    print("  Сервер готов. Откройте в браузере:", flush=True)
    print(f"  👉  http://localhost:{_startup_port}", flush=True)
    print(flush=True)
    print("  Для остановки нажмите Ctrl+C", flush=True)
    print("=" * 60, flush=True)
    print(flush=True)
    yield


app = FastAPI(title="Мультиагентные дебаты", version="1.0.0", lifespan=lifespan)

# Serve static files (for potential future assets)
static_dir = Path(__file__).parent / "static"
static_dir.mkdir(exist_ok=True)
app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

OUTPUT_DIR = Path("output")
OUTPUT_DIR.mkdir(exist_ok=True)


def _enrich_messages_with_profiles(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Add human_name, role, avatar, color from AGENT_PROFILES to each message."""
    enriched = []
    for m in messages:
        agent_name = m.get("name") or m.get("role") or "Unknown"
        profile = AGENT_PROFILES.get(agent_name, {
            "human_name": agent_name,
            "role": "",
            "avatar": "💬",
            "color": "#607D8B",
        })
        enriched.append({
            **m,
            "agent_name": agent_name,
            "human_name": profile["human_name"],
            "role": profile["role"],
            "avatar": profile["avatar"],
            "color": profile["color"],
        })
    return enriched


def _detect_rounds(messages: List[Dict[str, Any]], with_moderator: bool) -> List[Dict[str, Any]]:
    """
    Group messages into rounds for display.
    A round = one message from each non-moderator agent + optional moderator summary.
    """
    non_mod_agents = {"Optimist", "Skeptic", "Analyst"}
    rounds: List[Dict[str, Any]] = []
    current_round_msgs: List[Dict[str, Any]] = []
    current_round_num = 1
    non_mod_seen_in_round: set = set()

    for m in messages:
        agent_name = m.get("agent_name") or m.get("name") or ""

        # Skip the initial user prompt
        if agent_name == "User":
            continue

        if agent_name in non_mod_agents:
            # If this agent already spoke in the current round, start a new round
            if agent_name in non_mod_seen_in_round:
                rounds.append({
                    "round_num": current_round_num,
                    "messages": current_round_msgs,
                })
                current_round_num += 1
                current_round_msgs = []
                non_mod_seen_in_round = set()

            non_mod_seen_in_round.add(agent_name)
            current_round_msgs.append(m)
        elif agent_name == "Moderator":
            current_round_msgs.append(m)
            # Moderator message ends a round
            rounds.append({
                "round_num": current_round_num,
                "messages": current_round_msgs,
            })
            current_round_num += 1
            current_round_msgs = []
            non_mod_seen_in_round = set()
        else:
            current_round_msgs.append(m)

    # Flush remaining messages
    if current_round_msgs:
        rounds.append({
            "round_num": current_round_num,
            "messages": current_round_msgs,
        })

    return rounds


def run_debate(
    topic: str,
    rounds: int,
    with_moderator: bool,
    dry_run: bool,
    provider: str = "openai",
    model: str = "gpt-4o-mini",
    temperature: float = 0.7,
) -> Dict[str, Any]:
    """
    Run a debate and return structured result.
    Works in both dry-run and LLM modes.
    """
    rounds = ensure_min_rounds(rounds)
    ts = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    participants = ["Optimist", "Skeptic", "Analyst"] + (["Moderator"] if with_moderator else [])

    if dry_run:
        messages = generate_dry_run_messages(topic=topic, rounds=rounds, with_moderator=with_moderator)
        meta = {
            "timestamp_utc": ts,
            "topic": topic,
            "rounds_min": rounds,
            "with_moderator": with_moderator,
            "participants": participants,
            "mode": "dry-run",
        }
    else:
        # Real LLM mode
        import inspect
        from autogen import GroupChat, GroupChatManager, UserProxyAgent

        default_cfg = ProviderConfig(
            provider=provider,
            model=model,
            temperature=temperature,
            base_url=None,
            api_key=None,
        )

        per_agent = load_agent_provider_configs_from_env()
        optimist_cfg = per_agent.get("optimist", default_cfg)
        skeptic_cfg = per_agent.get("skeptic", default_cfg)
        analyst_cfg = per_agent.get("analyst", default_cfg)
        moderator_cfg = per_agent.get("moderator", default_cfg)

        optimist = create_optimist_agent(llm_config=build_llm_config(optimist_cfg))
        skeptic = create_skeptic_agent(llm_config=build_llm_config(skeptic_cfg))
        analyst = create_analyst_agent(llm_config=build_llm_config(analyst_cfg))

        agents = [optimist, skeptic, analyst]
        if with_moderator:
            agents.append(create_moderator_agent(llm_config=build_llm_config(moderator_cfg)))

        user = UserProxyAgent(
            name="User",
            system_message="Ты запускаешь дебаты и не участвуешь в аргументации.",
            human_input_mode="NEVER",
            code_execution_config=False,
        )

        max_round = max(12, rounds * max(3, len(agents)) + (3 if with_moderator else 0))

        groupchat_kwargs: Dict[str, Any] = {
            "agents": agents,
            "messages": [],
            "max_round": max_round,
        }

        pick_next = speaker_selection_method_factory(agents_in_order=agents, with_moderator=with_moderator)
        speaker_selection_enabled = False

        try:
            sig = inspect.signature(GroupChat)
            if "speaker_selection_method" in sig.parameters:
                groupchat = GroupChat(**groupchat_kwargs, speaker_selection_method=pick_next)
                speaker_selection_enabled = True
            else:
                groupchat = GroupChat(**groupchat_kwargs)
        except Exception:
            try:
                groupchat = GroupChat(**groupchat_kwargs, speaker_selection_method=pick_next)
                speaker_selection_enabled = True
            except TypeError:
                groupchat = GroupChat(**groupchat_kwargs)

        manager = GroupChatManager(groupchat=groupchat, is_termination_msg=is_termination_msg)

        if hasattr(groupchat, "speaker_selection_method"):
            try:
                setattr(groupchat, "speaker_selection_method", pick_next)
                speaker_selection_enabled = True
            except Exception:
                pass

        opening = build_debate_opening_prompt(topic=topic, rounds=rounds, with_moderator=with_moderator)
        user.initiate_chat(manager, message=opening)

        messages = groupchat.messages
        meta = {
            "timestamp_utc": ts,
            "topic": topic,
            "rounds_min": rounds,
            "with_moderator": with_moderator,
            "participants": [getattr(a, "name", "Unknown") for a in agents],
            "llm_default": asdict(default_cfg),
            "max_round": max_round,
            "speaker_selection_custom_enabled": speaker_selection_enabled,
            "mode": "llm",
        }

    # Enrich messages with profiles
    enriched = _enrich_messages_with_profiles(messages)

    # Detect rounds for the UI
    detected_rounds = _detect_rounds(enriched, with_moderator)

    # Build summary
    summary = build_structured_summary(messages, topic=topic, participants=participants)

    # Save to files
    run_id = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = OUTPUT_DIR / f"debate_{run_id}.md"
    summary_path = OUTPUT_DIR / f"debate_{run_id}_summary.json"
    log_path.write_text(messages_to_markdown(messages, meta=meta), encoding="utf-8")
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "success": True,
        "meta": meta,
        "rounds": detected_rounds,
        "all_messages": enriched,
        "summary": summary,
        "files": {
            "log": str(log_path),
            "summary": str(summary_path),
        },
    }


@app.get("/", response_class=HTMLResponse)
async def index():
    """Serve the main page."""
    html_path = Path(__file__).parent / "templates" / "index.html"
    return HTMLResponse(content=html_path.read_text(encoding="utf-8"))


@app.get("/api/profiles")
async def get_profiles():
    """Return agent profiles for the frontend."""
    return JSONResponse(content=AGENT_PROFILES)


def _log(msg: str) -> None:
    """Print a timestamped log message to the console."""
    ts = dt.datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


@app.post("/api/debate")
async def start_debate(request: Request):
    """Run a debate and return results."""
    try:
        body = await request.json()
        topic = (body.get("topic") or "").strip()
        if not topic:
            return JSONResponse(content={"success": False, "error": "Тема не указана."}, status_code=400)

        rounds = int(body.get("rounds", 3))
        if rounds < 3:
            return JSONResponse(content={"success": False, "error": "Минимум 3 раунда."}, status_code=400)

        with_moderator = bool(body.get("with_moderator", True))
        dry_run = bool(body.get("dry_run", False))
        provider = body.get("provider", "openai")
        model = body.get("model", "gpt-4o-mini")
        temperature = float(body.get("temperature", 0.7))

        mode_str = "dry-run" if dry_run else f"{provider}/{model}"
        _log(f"Новый запрос: «{topic[:60]}...» | раундов: {rounds} | модератор: {'да' if with_moderator else 'нет'} | режим: {mode_str}")

        result = run_debate(
            topic=topic,
            rounds=rounds,
            with_moderator=with_moderator,
            dry_run=dry_run,
            provider=provider,
            model=model,
            temperature=temperature,
        )

        msg_count = len(result.get("all_messages", []))
        files = result.get("files", {})
        _log(f"Дебаты завершены: {msg_count} сообщений | лог: {files.get('log', '?')} | summary: {files.get('summary', '?')}")

        return JSONResponse(content=result)

    except LLMConfigError as e:
        _log(f"ОШИБКА конфигурации LLM: {e}")
        return JSONResponse(
            content={"success": False, "error": f"Ошибка конфигурации LLM: {str(e)}"},
            status_code=400,
        )
    except Exception as e:
        _log(f"ОШИБКА: {e}")
        return JSONResponse(
            content={"success": False, "error": str(e), "traceback": traceback.format_exc()},
            status_code=500,
        )


if __name__ == "__main__":
    import argparse
    import uvicorn

    parser = argparse.ArgumentParser(description="Веб-приложение: Мультиагентные дебаты с AutoGen")
    parser.add_argument("--port", type=int, default=8000, help="Порт (по умолчанию 8000)")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Хост (по умолчанию 0.0.0.0)")
    cli_args = parser.parse_args()

    _startup_port = cli_args.port

    uvicorn.run("app:app", host=cli_args.host, port=cli_args.port, reload=True)
