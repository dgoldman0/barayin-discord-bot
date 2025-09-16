"""
Discord LLM Router Bot (Python)
--------------------------------
A single-file Discord bot that uses OpenAI's Responses API with **Structured Outputs**
(JSON Schema) and a routing LLM to decide what to do for each activity in
monitored channels (or DMs, if enabled).

Highlights
- Router LLM (e.g., "gpt-5-nano") chooses: noop | channel_response | command | memo_to_self | external_command
- Separate structured-output schemas per regime (channel response, command parsing, memo, external)
- Works across multiple channels, replies, and DMs (based on local settings)
- Pluggable settings (server name, tone, rules, channel allowlist, etc.) with sensible defaults
- Extensible external command registry (placeholders provided)

Setup
- `pip install discord.py openai pydantic pyyaml`
- Set environment variables:
    - `DISCORD_TOKEN` — Discord bot token
    - OpenAI credentials are read from the environment by the official SDK (no mention of keys in code)
- (Optional) Create a `bot_settings.yaml` in the same folder to override defaults (see DEFAULT_SETTINGS below)

Note on Discord account type
- This file implements a standard Discord **bot** user (with the bot badge), which is the supported approach by Discord.

Run
- `python discord_llm_router_bot.py`
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import textwrap
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import discord
from discord import Message

try:
    import yaml  # type: ignore
except Exception:  # pragma: no cover - optional
    yaml = None

from openai import OpenAI

# ---------------------------
# Logging
# ---------------------------
logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s:%(name)s: %(message)s",
)
log = logging.getLogger("router-bot")

# ---------------------------
# Local settings (overridable)
# ---------------------------
DEFAULT_SETTINGS: Dict[str, Any] = {
    "server": {
        "name": "Your Server",
        "rules": [
            "Be kind and constructive.",
            "Keep discussions on-topic for each channel.",
            "Avoid spam and respect moderators.",
        ],
        "moderation_contact": "@mods",
    },
    "behavior": {
        "tone": "friendly, cooperative, concise",
        "voice": "practical helper",
        "safety": "avoid private data exposure; avoid unsafe guidance; defer to server rules",
        "mention_policy": "only mention when necessary",
    },
    "monitoring": {
        # If empty, all channels are considered authorized
        "authorized_channel_ids": [],  # e.g., [123456789012345678, 987654321098765432]
        "monitor_replies": True,       # if True, reply to message replies/threads as well
        "dm_enabled": True,            # allow DM interactions with the bot
        "ignore_bots": True,           # skip messages from other bots
    },
    "llm": {
        # You can swap these to your preferred models
        "router_model": "gpt-5-nano",
        "channel_model": "gpt-5-nano",
        "command_model": "gpt-5-nano",
        "memo_model": "gpt-5-nano",
        "external_model": "gpt-5-nano",
        # Max tokens / temperature defaults per regime
        "temperature": 0.2,
        "max_output_tokens": 800,
    },
    "storage": {
        "data_dir": "./bot_data",
        "memos_file": "memos.json",
    },
}

SETTINGS_FILE = os.getenv("BOT_SETTINGS_FILE", "bot_settings.yaml")


def load_settings() -> Dict[str, Any]:
    cfg = DEFAULT_SETTINGS.copy()
    # Deep-merge helper
    def deep_merge(a: Dict[str, Any], b: Dict[str, Any]) -> Dict[str, Any]:
        out = a.copy()
        for k, v in b.items():
            if isinstance(v, dict) and isinstance(out.get(k), dict):
                out[k] = deep_merge(out[k], v)
            else:
                out[k] = v
        return out

    p = Path(SETTINGS_FILE)
    if p.exists() and yaml is not None:
        with p.open("r", encoding="utf-8") as f:
            try:
                user_cfg = yaml.safe_load(f) or {}
                cfg = deep_merge(cfg, user_cfg)
                log.info("Loaded overrides from %s", SETTINGS_FILE)
            except Exception as e:  # pragma: no cover
                log.warning("Could not parse %s: %s", SETTINGS_FILE, e)
    else:
        log.info("Using default settings (create %s to override)", SETTINGS_FILE)
    return cfg


SETTINGS = load_settings()

# Ensure storage directory exists
DATA_DIR = Path(SETTINGS["storage"]["data_dir"]).resolve()
DATA_DIR.mkdir(parents=True, exist_ok=True)
MEMOS_PATH = DATA_DIR / SETTINGS["storage"]["memos_file"]

# ---------------------------
# OpenAI client
# ---------------------------
client = OpenAI()  # Credentials taken from environment

# ---------------------------
# Structured Output Schemas (JSON Schema)
# ---------------------------
ROUTER_SCHEMA = {
    "name": "router_decision",
    "schema": {
        "$schema": "http://json-schema.org/draft-07/schema#",
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "decision": {
                "type": "string",
                "enum": [
                    "noop",
                    "channel_response",
                    "command",
                    "memo_to_self",
                    "external_command"
                ],
                "description": "Top-level route to run.",
            },
            "reason": {"type": "string"},
            "priority": {"type": "integer", "minimum": 0, "maximum": 100},
            "targets": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Optional list of usernames/ids/topics to target.",
            },
        },
        "required": ["decision", "reason"],
    },
    "strict": True,
}

CHANNEL_RESPONSE_SCHEMA = {
    "name": "channel_response_payload",
    "schema": {
        "$schema": "http://json-schema.org/draft-07/schema#",
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "reply_text": {"type": "string"},
            "should_thread": {"type": "boolean", "default": True},
            "mention_author": {"type": "boolean", "default": False},
            "tone": {"type": "string"},
            "notes": {"type": "string"},
        },
        "required": ["reply_text"],
    },
    "strict": True,
}

COMMAND_SCHEMA = {
    "name": "command_payload",
    "schema": {
        "$schema": "http://json-schema.org/draft-07/schema#",
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "name": {"type": "string", "description": "Normalized command name"},
            "args": {"type": "object", "additionalProperties": True},
            "private": {"type": "boolean", "default": False},
            "ack_text": {"type": "string", "description": "Short acknowledgement to show before running"},
        },
        "required": ["name"],
    },
    "strict": True,
}

MEMO_SCHEMA = {
    "name": "memo_payload",
    "schema": {
        "$schema": "http://json-schema.org/draft-07/schema#",
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "title": {"type": "string"},
            "body": {"type": "string"},
            "tags": {"type": "array", "items": {"type": "string"}},
            "visibility": {"type": "string", "enum": ["private", "channel_ack"]},
        },
        "required": ["title", "body"],
    },
    "strict": True,
}

EXTERNAL_SCHEMA = {
    "name": "external_command_payload",
    "schema": {
        "$schema": "http://json-schema.org/draft-07/schema#",
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "command": {"type": "string"},
            "args": {"type": "object", "additionalProperties": True},
            "expect_output": {"type": "boolean", "default": True},
            "fallback_reply": {"type": "string"},
        },
        "required": ["command"],
    },
    "strict": True,
}

# ---------------------------
# Helper: Structured Output call
# ---------------------------
async def call_structured(
    model: str,
    system: str,
    user_content: str,
    schema: Dict[str, Any],
    temperature: float = SETTINGS["llm"]["temperature"],
    max_output_tokens: int = SETTINGS["llm"]["max_output_tokens"],
) -> Dict[str, Any]:
    """Call OpenAI Responses API for a JSON-structured output.

    Uses `extra_body` to pass `response_format` for SDK versions that
    haven't added it as a first-class argument yet.
    """
    # The SDK call is sync; run in thread to avoid blocking the loop
    def _sync_call() -> Dict[str, Any]:
        resp = client.responses.create(
            model=model,
            instructions=system,
            input=user_content,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
            text={
                "format": {
                    "type": "json_schema",
                    # Use the provided schema wrapper: {name, schema, strict}
                    "name": schema.get("name", "structured_output"),
                    "schema": schema.get("schema", {}),
                    "strict": schema.get("strict", True),
                }
            },
        )

        # Prefer the convenience property when available
        raw = getattr(resp, "output_text", None)
        if isinstance(raw, str) and raw.strip():
            return json.loads(raw)

        # Fallback: walk the output items
        try:
            text_chunks: List[str] = []
            for item in getattr(resp, "output", []) or []:
                if getattr(item, "type", None) == "message":
                    for c in getattr(item, "content", []) or []:
                        if getattr(c, "type", None) == "output_text":
                            text_chunks.append(getattr(c, "text", ""))
            raw2 = "".join(text_chunks).strip()
            if raw2:
                return json.loads(raw2)
        except Exception:
            pass

        # Last resort: raise a helpful error
        raise RuntimeError("Structured call returned no JSON text. Check model and schema.")

    return await asyncio.to_thread(_sync_call)


# ---------------------------
# External command registry (extensible)
# ---------------------------
class ExternalCommandError(Exception):
    pass


def cmd_roll_dice(args: Dict[str, Any]) -> str:
    import random
    sides = int(args.get("sides", 6))
    rolls = int(args.get("rolls", 1))
    results = [random.randint(1, sides) for _ in range(rolls)]
    return f"🎲 d{sides} x{rolls} → {results} (sum={sum(results)})"


def cmd_echo(args: Dict[str, Any]) -> str:
    return str(args.get("text", ""))


EXTERNAL_COMMANDS = {
    "roll_dice": cmd_roll_dice,
    "echo": cmd_echo,
    # Add your real integrations here, e.g., jira_create, pagerduty_ack, etc.
}


# ---------------------------
# Memo storage
# ---------------------------
class MemoStore:
    def __init__(self, path: Path):
        self.path = path
        if not self.path.exists():
            self._write({"memos": []})

    def _read(self) -> Dict[str, Any]:
        try:
            return json.loads(self.path.read_text(encoding="utf-8"))
        except Exception:
            return {"memos": []}

    def _write(self, data: Dict[str, Any]) -> None:
        self.path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

    def add(self, title: str, body: str, tags: Optional[List[str]] = None) -> None:
        data = self._read()
        data.setdefault("memos", []).append(
            {
                "title": title,
                "body": body,
                "tags": tags or [],
            }
        )
        self._write(data)

    def list_titles(self) -> List[str]:
        return [m.get("title", "") for m in self._read().get("memos", [])]


MEMOS = MemoStore(MEMOS_PATH)

# ---------------------------
# Prompt templates
# ---------------------------
BASE_SYSTEM = f"""
You are a cooperative Discord bot operating in the server "{SETTINGS['server']['name']}".
You value teamwork, clarity, and usefulness. Follow server rules and the style below.

Server rules:
- """
BASE_SYSTEM += "\n- ".join(SETTINGS["server"]["rules"]) + "\n"
BASE_SYSTEM += f"""
Behavior style: {SETTINGS['behavior']['tone']}; voice: {SETTINGS['behavior']['voice']}.
Safety: {SETTINGS['behavior']['safety']}.
Only mention people if it adds value ({SETTINGS['behavior']['mention_policy']}).
"""

ROUTER_SYSTEM = BASE_SYSTEM + """
You are the **router**. Decide which regime to run next based on the latest activity:
- `noop`: no action needed
- `channel_response`: craft a helpful reply to the channel
- `command`: a user intends to invoke a bot command
- `memo_to_self`: store a note for future use
- `external_command`: call an external integration/utility (e.g., roll_dice)

Choose exactly one `decision`. Prefer channel_response for small talk or questions.
If the content targets tools or integrations, prefer `external_command`.
If the user clearly asks for a bot command (e.g., !help or /something), choose `command`.
When unsure but a response seems beneficial, choose `channel_response`.
"""

CHANNEL_SYSTEM = BASE_SYSTEM + """
You are the **channel responder**. Provide a concise, kind, and practical reply tailored to the channel context.
Respect tone and server rules. Avoid revealing private information.
Return only the JSON fields requested by the schema.
"""

COMMAND_SYSTEM = BASE_SYSTEM + """
You are the **command interpreter**. Parse the intended command from the user's message.
Normalize the command name to a simple token (e.g., "help", "ping", "summarize", "memo", "dice").
Extract simple key-value args. If values are unclear, infer reasonable defaults.
Return a short `ack_text` suitable for immediate feedback.
"""

MEMO_SYSTEM = BASE_SYSTEM + """
You are the **memo assistant**. Create a short, useful memo from the user's content for later retrieval.
Focus on key details and next steps.
"""

EXTERNAL_SYSTEM = BASE_SYSTEM + """
You are the **external command planner**. Choose one known external command and the minimal args.
If a specific tool is mentioned (e.g., dice), map to an available command.
Aim for a deterministic and safe action with a short fallback reply.
Known commands: roll_dice(sides:int=6, rolls:int=1), echo(text:str).
"""

# ---------------------------
# Discord Client
# ---------------------------
INTENTS = discord.Intents.default()
INTENTS.message_content = True
INTENTS.messages = True
INTENTS.guilds = True
INTENTS.members = False

client_discord = discord.Client(intents=INTENTS)


def channel_authorized(message: Message) -> bool:
    allowed = SETTINGS["monitoring"]["authorized_channel_ids"]
    if message.guild is None:
        # DM message
        return SETTINGS["monitoring"]["dm_enabled"]
    if not allowed:
        return True
    return message.channel.id in allowed


async def route_message(message: Message) -> Dict[str, Any]:
    # Build a compact user_content for the router
    author = f"{message.author}"
    channel = f"DM" if message.guild is None else f"#{getattr(message.channel, 'name', message.channel.id)}"
    reply_to = None
    if message.reference and message.reference.resolved:
        reply_to = getattr(message.reference.resolved, "content", "")

    user_content = textwrap.dedent(f"""
    Latest activity snapshot:
    - Channel: {channel}
    - Author: {author}
    - Is reply/thread: {bool(message.reference)}
    - Content:
    """
    ).strip() + "\n" + (message.content or "")

    if reply_to:
        user_content += "\n\nReplied-to message:\n" + reply_to

    return await call_structured(
        SETTINGS["llm"]["router_model"],
        ROUTER_SYSTEM,
        user_content,
        ROUTER_SCHEMA,
    )


async def handle_channel_response(message: Message) -> None:
    payload = await call_structured(
        SETTINGS["llm"]["channel_model"],
        CHANNEL_SYSTEM,
        message.content or "",
        CHANNEL_RESPONSE_SCHEMA,
    )
    reply_text = payload.get("reply_text", "")
    should_thread = payload.get("should_thread", True)
    mention_author = payload.get("mention_author", False)

    ref = message.to_reference() if should_thread else None
    content = (f"{message.author.mention} " if mention_author else "") + reply_text
    await message.reply(content=content, mention_author=False, reference=ref)


async def handle_command(message: Message) -> None:
    payload = await call_structured(
        SETTINGS["llm"]["command_model"],
        COMMAND_SYSTEM,
        message.content or "",
        COMMAND_SCHEMA,
    )
    name = (payload.get("name") or "").lower().strip()
    args = payload.get("args", {})
    ack = payload.get("ack_text")
    private = bool(payload.get("private", False))

    if ack:
        if private and SETTINGS["monitoring"]["dm_enabled"]:
            try:
                await message.author.send(ack)
            except Exception:
                await message.reply(ack)
        else:
            await message.reply(ack)

    # Simple built-in commands
    if name in {"help", "/help", "?"}:
        text = (
            "Here for you! Commands: help, ping, memo(title/body), summarize, dice(sides,rolls). "
            "External examples: roll_dice, echo."
        )
        await message.reply(text)
        return
    if name in {"ping"}:
        await message.reply("pong")
        return
    if name.startswith("memo"):
        title = args.get("title") or "Untitled"
        body = args.get("body") or (message.content or "")
        tags = args.get("tags") or []
        MEMOS.add(title=title, body=body, tags=tags)
        await message.reply(f"Saved memo ‘{title}’. Total: {len(MEMOS.list_titles())}.")
        return
    if name.startswith("summarize"):
        # Use channel model to summarize the referenced or recent content (simple: summarize current msg)
        summary = await call_structured(
            SETTINGS["llm"]["channel_model"],
            CHANNEL_SYSTEM,
            f"Summarize briefly and actionably:\n\n{message.content}",
            CHANNEL_RESPONSE_SCHEMA,
        )
        await message.reply(summary.get("reply_text", "Summary ready."))
        return
    if name.startswith("dice"):
        out = cmd_roll_dice(args)
        await message.reply(out)
        return

    await message.reply(f"Command ‘{name}’ ready for your integrations. Add it in EXTERNAL_COMMANDS if needed.")


async def handle_memo(message: Message) -> None:
    payload = await call_structured(
        SETTINGS["llm"]["memo_model"],
        MEMO_SYSTEM,
        message.content or "",
        MEMO_SCHEMA,
    )
    MEMOS.add(title=payload["title"], body=payload["body"], tags=payload.get("tags"))
    vis = payload.get("visibility", "channel_ack")
    if vis == "channel_ack":
        await message.reply(f"Saved memo ‘{payload['title']}’. ✅")
    else:
        try:
            await message.author.send(f"Saved memo ‘{payload['title']}’. ✅")
        except Exception:
            await message.reply(f"Saved memo ‘{payload['title']}’. ✅ (DM unavailable)")


async def handle_external(message: Message) -> None:
    payload = await call_structured(
        SETTINGS["llm"]["external_model"],
        EXTERNAL_SYSTEM,
        message.content or "",
        EXTERNAL_SCHEMA,
    )
    cmd = (payload.get("command") or "").lower().strip()
    args = payload.get("args", {})
    fallback = payload.get("fallback_reply") or "All set."

    func = EXTERNAL_COMMANDS.get(cmd)
    if func:
        try:
            result = func(args)
            await message.reply(result)
            return
        except Exception as e:
            await message.reply(f"Tried {cmd} and encountered an issue: {e}. {fallback}")
            return
    else:
        await message.reply(f"Command {cmd} is available to add. {fallback}")


@client_discord.event
async def on_ready():
    log.info("Logged in as %s (id=%s)", client_discord.user, client_discord.user.id)


@client_discord.event
async def on_message(message: Message):
    # Basic filters
    if message.author == client_discord.user:
        return
    if SETTINGS["monitoring"]["ignore_bots"] and getattr(message.author, "bot", False):
        return
    if not channel_authorized(message):
        return
    if message.guild is not None and not SETTINGS["monitoring"]["monitor_replies"]:
        # Skip replies/threads if monitoring of replies disabled
        if message.reference is not None:
            return

    print(message.content)

    try:
        decision = await route_message(message)
    except Exception as e:
        log.exception("Router error: %s", e)
        await message.channel.send("Router is warming up. Try again.")
        return

    action = decision.get("decision", "noop")
    log.info("Route: %s | reason=%s", action, decision.get("reason"))

    try:
        if action == "channel_response":
            await handle_channel_response(message)
        elif action == "command":
            await handle_command(message)
        elif action == "memo_to_self":
            await handle_memo(message)
        elif action == "external_command":
            await handle_external(message)
        else:
            # noop
            pass
    except Exception:
        log.exception("Handler failure for %s", action)
        await message.reply("Something went sideways while handling that. Ready for another try.")


@client_discord.event
async def on_message_edit(before: Message, after: Message):
    # Treat edits as activity the router can observe
    if after.author == client_discord.user:
        return
    if SETTINGS["monitoring"]["ignore_bots"] and getattr(after.author, "bot", False):
        return
    if not channel_authorized(after):
        return

    try:
        decision = await route_message(after)
    except Exception:
        return

    action = decision.get("decision", "noop")
    if action in {"channel_response", "command", "memo_to_self", "external_command"}:
        await on_message(after)


# ---------------------------
# Entrypoint
# ---------------------------
if __name__ == "__main__":
    token = os.getenv("DISCORD_TOKEN")
    if not token:
        raise SystemExit("Please set DISCORD_TOKEN in your environment.")
    client_discord.run(token)
