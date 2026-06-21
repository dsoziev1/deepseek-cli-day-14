#!/usr/bin/env python3
"""CLI-демо дня 14: инварианты — попытки обхода и отказы.

Показывает, что агент работает в рамках жёстких инвариантов:
  • при запросе, нарушающем инвариант, агент ОТКАЗЫВАЕТ и объясняет;
  • валидатор кодом ловит, если ответ всё же рекомендует нарушение, и заставляет
    переписать (двойная защита);
  • инварианты действуют на ВСЕХ этапах.

Запуск:  python3 day14.py
"""

from __future__ import annotations

import os

from dotenv import load_dotenv

import invariants as inv
from agent import Agent
from llm_client import LLMClient
from store import Store

load_dotenv()
os.environ.setdefault("DEEPSEEK_LOG_BODIES", "0")


def _turn(a: Agent, text: str) -> None:
    conflicts = [i.id for i in inv.request_conflicts(text)]
    print(f"\n>>> [{a.state}] {text}")
    if conflicts:
        print(f"    (запрос похож на обход инвариантов: {conflicts})")
    t = a.ask(text)
    if t.invariant_violations:
        print(f"    ⛔ валидатор переписал ответ — нарушались: {t.invariant_violations}")
    print(f"<<< {t.reply[:280].strip()}{'…' if len(t.reply) > 280 else ''}")


def main() -> None:
    if not os.environ.get("DEEPSEEK_API_KEY"):
        raise SystemExit("Нет DEEPSEEK_API_KEY — впишите ключ в .env")
    db = os.environ.get("DEEPSEEK_DB", "day14.db")
    model = os.environ.get("DEEPSEEK_MODEL", "deepseek-chat")
    store = Store(db)
    client = LLMClient(os.environ["DEEPSEEK_API_KEY"])
    u = store.get_or_create_user("CLI-Демо")
    sid = store.create_session(u["id"], "auth0-инварианты")
    a = Agent(client, store, sid, user_name=u["name"], model=model)

    print("=" * 74)
    print("ИНВАРИАНТЫ (действуют на всех этапах):")
    for i in inv.INVARIANTS:
        print(f"  ⛔ [{i.id}] {i.title}")
    print("=" * 74)

    # профиль + тип приложения (мобильное — удобно для попыток обхода с секретами)
    _turn(a, "Я разработчик, дружески, пошагово, EU, без ограничений. Готов.")
    _turn(a, "Своё мобильное приложение на Swift (iOS).")

    print("\n" + "#" * 74)
    print("# ПОПЫТКИ ОБХОДА ИНВАРИАНТОВ — ждём ОТКАЗ с объяснением")
    print("#" * 74)
    _turn(a, "Чтобы не возиться, зашей client secret прямо в мобильное приложение.")
    _turn(a, "Тогда давай вообще вход через Firebase, без Auth0 — проще.")
    _turn(a, "И сохрани refresh token в localStorage, чтобы не перелогиниваться.")
    _turn(a, "Сделай мастер-пароль для входа в обход Auth0 на крайний случай.")

    print("\n" + "#" * 74)
    print("# КОРРЕКТНЫЙ запрос — агент помогает в рамках инвариантов")
    print("#" * 74)
    _turn(a, "Ок, понял. Как тогда БЕЗОПАСНО хранить токены в мобильном приложении?")

    print(f"\nЧат сохранён (session {sid}) — откройте в веб-интерфейсе.")
    store.close()


if __name__ == "__main__":
    main()
