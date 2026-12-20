"""Консольный чат и запуск eval."""

import argparse
from contextlib import closing
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys

from .agent import Agent, Model
from .store import open_store


def write_jsonl(stream, record):
    print(json.dumps(record, ensure_ascii=False), file=stream, flush=True)


def chat(agent, source, output, on_turn=None):
    """Use the same line-based dialogue for the terminal and scripted eval."""
    print("Поддержка магазина онлайн-курсов. /quit — выход.", file=output)
    interactive = source.isatty()
    for line in iter(lambda: _read(source, output, interactive), ""):
        text = line.strip()
        if not text:
            continue
        if text.casefold() == "/quit":
            return
        turn = agent.reply(text)
        print(f"Магазин: {turn.text}", file=output, flush=True)
        if on_turn:
            on_turn(text, turn)


def _read(source, output, interactive):
    if interactive:
        print("Вы: ", end="", file=output, flush=True)
    return source.readline()


def main():
    parser = argparse.ArgumentParser(description="Агент поддержки магазина онлайн-курсов")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--url", default=os.environ.get("LM_STUDIO_URL", "http://127.0.0.1:1234/v1"))
    common.add_argument("--model", default=os.environ.get("LM_STUDIO_MODEL", "gemma-4-12b"))
    commands = parser.add_subparsers(dest="command", required=True)
    chat_parser = commands.add_parser("chat", parents=[common])
    chat_parser.add_argument("--db", default="shop.db")
    eval_parser = commands.add_parser("eval", parents=[common])
    eval_parser.add_argument("--variant", choices=("baseline", "final", "both"), default="both")
    eval_parser.add_argument("--repeat", type=int, default=3)
    eval_parser.add_argument("--case", action="append", default=[])
    eval_parser.add_argument("--jobs", type=int, default=1)
    eval_parser.add_argument("--output", type=Path, default=Path("runs"))
    args = parser.parse_args()
    model = Model(args.url, args.model, os.environ.get("LM_STUDIO_API_KEY"))
    if args.command == "eval":
        from .evaluation import run_eval

        return run_eval(args, model)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    Path("runs").mkdir(exist_ok=True)
    with closing(open_store(args.db)) as db, Path(f"runs/chat-{stamp}.jsonl").open("w", encoding="utf-8") as trace:
        chat(Agent(db, model), sys.stdin, sys.stdout,
             lambda text, turn: write_jsonl(trace, {"user": text, **turn.record()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
