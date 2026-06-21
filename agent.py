#!/usr/bin/env python3
"""Слой 2 — Agent: Auth0-ассистент с task state machine и профилем (День 13).

Подключение к Auth0 ведётся как формализованная задача — конечный автомат
(statemachine.py): profile → app_intake → provisioning → setup → testing →
support → done. У задачи всегда есть ЭТАП, ТЕКУЩИЙ ШАГ (номер) и ОЖИДАЕМОЕ
ДЕЙСТВИЕ. Переходы ЖЁСТКИЕ (только на соседний этап, ±1): вперёд — автоматически,
когда данные этапа собраны (или пользователь говорит «дальше» на этапах-советах);
назад — методом back(). Этап хранится в БД → после перезапуска агент продолжает
с того же места без повторных объяснений.

Поверх — персонализация (профиль, profile.py) и режим обучения базы знаний
(ортогонален этапу: задача ставится на паузу).
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field

import invariants as inv
import memory as mem
import statemachine as sm
import tokens as tok
from llm_client import LLMClient
from memory import AgentKnowledge, MemorySnapshot, WorkingMemory
from profile import UserProfile, infer_from_history, profile_rules
from store import Store

SYSTEM_PROMPT = (
    "Ты — ассистент-эксперт по подключению и настройке приложений в Auth0. Ты "
    "ведёшь пользователя по этапам: профиль → тип приложения → способ добавления "
    "пользователей → подключение → тестирование → поддержка. Опирайся на БАЗУ "
    "ЗНАНИЙ и ОБЯЗАТЕЛЬНО подстраивайся под ПРОФИЛЬ пользователя. Строго следуй "
    "блоку текущего этапа и не перескакивай этапы."
)


@dataclass
class TurnResult:
    reply: str
    message_tokens: int
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    cost_usd: float
    cumulative_prompt: int
    cumulative_completion: int
    cumulative_cost: float
    keep_last: int
    payload_estimate: int
    sent_messages: int
    # состояние задачи
    state: str
    prev_state: str
    transitioned: bool
    step: int
    total_steps: int
    expected_action: str
    stage_missing: list
    training: bool
    # память
    profile_count: int
    kb_count: int
    working_count: int
    short_count: int
    route: dict
    route_tokens: int
    route_cost: float
    active_task_id: str
    # инварианты: какие нарушения поймал валидатор (и ответ был переписан)
    invariant_violations: list = field(default_factory=list)
    invariant_tokens: int = 0


class Agent:
    """Auth0-ассистент: task state machine + профиль + база знаний."""

    def __init__(self, client: LLMClient, store: Store, session_id: str,
                 user_name: str | None = None, system_prompt: str | None = None,
                 model: str = "deepseek-chat", temperature: float = 0.4) -> None:
        self._client = client
        self._store = store
        self.session_id = session_id
        self.user_name = user_name
        self.model = model
        self.temperature = temperature
        self.system_prompt = system_prompt or SYSTEM_PROMPT
        self.max_context_tokens = tok.context_limit(model)

        meta = store.get_session_meta(session_id) or {}
        self.keep_last = meta.get("keep_last", 8)
        self.active_branch_id = meta.get("active_branch_id")
        self._load_branch()

        self.state = meta.get("state") or "profile"
        self.training = bool(meta.get("training_mode", 0))
        self.active_task_id = meta.get("active_task_id") or session_id
        self.user_id = store.session_owner(session_id)
        self.profile = UserProfile(store, self.user_id)
        self.kb = AgentKnowledge(store)
        self.working = WorkingMemory(store, session_id, self.active_task_id)

        # Известный пользователь (профиль собран/пропущен) не проходит этап profile
        # заново — но дальше по этапам авто-перескок не делаем (сохраняем resume).
        if self.state == "profile" and self._profile_ready():
            self._set_state("app_intake")

        self.cumulative_prompt = 0
        self.cumulative_completion = 0
        self.cumulative_cost = 0.0

    # --- краткосрочная память -------------------------------------------

    def _load_branch(self) -> None:
        history = self._store.branch_messages(self.active_branch_id) \
            if self.active_branch_id else []
        self.messages = [{"role": "system", "content": self.system_prompt}, *history]

    def set_keep_last(self, keep_last: int) -> None:
        self.keep_last = max(1, int(keep_last))
        self._store.update_strategy(self.session_id, "memory", self.keep_last)

    # --- профиль / завершённость этапа ----------------------------------

    def _profile_ready(self) -> bool:
        """Профиль собран (обязательные поля) или пользователь отказался от анкеты."""
        return (not sm.stage_missing("profile", {}, self.profile.kinds())
                or self.profile.is_skipped())

    def _spec(self) -> dict:
        return self.working.spec()

    def _stage_ready(self) -> bool:
        """Данные текущего этапа собраны (для profile — профиль готов/пропущен)."""
        if self.state == "profile":
            return self._profile_ready()
        return sm.stage_data_ready(self.state, self._spec(), self.profile.kinds())

    def stage_missing(self) -> list:
        if self.state == "profile":
            return [] if self._profile_ready() else \
                sm.stage_missing("profile", {}, self.profile.kinds())
        return sm.stage_missing(self.state, self._spec(), self.profile.kinds())

    # --- машина состояний: жёсткие переходы ±1 --------------------------

    def _set_state(self, state: str) -> bool:
        """Переход разрешён ТОЛЬКО на соседний этап (±1)."""
        if state == self.state or not sm.can_transition(self.state, state):
            return False
        self.state = state
        self._store.set_state(self.session_id, state)
        return True

    def _maybe_advance(self, consented: bool) -> bool:
        """Переход ВПЕРЁД на +1, если есть согласие И данные этапа собраны.
        Согласие — метка [[ADVANCE]] от агента или запасные слова пользователя
        (одно согласие = один шаг)."""
        moved = False
        for _ in range(len(sm.TASK_STATES)):
            if self.state == "done" or not (consented and self._stage_ready()):
                break
            nxt = sm.next_state(self.state)
            if nxt == self.state or not self._set_state(nxt):
                break
            moved = True
            consented = False      # один сигнал согласия — один шаг
        return moved

    def _auto_advance_ready_stages(self) -> bool:
        """Этапы СБОРА ДАННЫХ (profile, app_intake, provisioning) продвигаются сами,
        как только их данные собраны — сам факт сбора и есть сигнал завершения.
        Этапы-СОВЕТЫ (setup/testing/support) тут не трогаем: для них данных нет,
        вперёд с них двигаемся только по согласию пользователя (см. _maybe_advance).
        Без этого автомат отставал от текста: профиль/тип уже собраны, а статус
        висел на месте, пока пользователь не скажет «дальше»."""
        moved = False
        for _ in range(len(sm.TASK_STATES)):
            if (self.state == "done" or self.state in sm.ADVICE_STATES
                    or not self._stage_ready()):
                break
            nxt = sm.next_state(self.state)
            if nxt == self.state or not self._set_state(nxt):
                break
            moved = True
        return moved

    def back(self) -> bool:
        """Назад на предыдущий этап (кнопка). Жёстко на −1."""
        return self._set_state(sm.prev_state(self.state))

    def advance(self) -> bool:
        """Вперёд на +1 вручную (кнопка «Далее» = явное согласие). Двигается только
        если данные этапа собраны; перескок невозможен."""
        if self.state != "done" and self._stage_ready():
            return self._set_state(sm.next_state(self.state))
        return False

    def new_task(self) -> str:
        """Новое подключение: чистая рабочая память, этап → profile (профиль
        известного пользователя пропускается автоматически)."""
        task_id = str(uuid.uuid4())
        self.working.reset_task(task_id)
        self.active_task_id = task_id
        self._store.set_active_task(self.session_id, task_id)
        self.state = "profile"
        self._store.set_state(self.session_id, "profile")
        if self._profile_ready():
            self._set_state("app_intake")
        return self.state

    # --- режим обучения (ортогонален этапу) -----------------------------

    def set_training(self, on: bool) -> None:
        self.training = on
        self._store.set_training(self.session_id, on)

    # --- персонализация: способ 2 (анализ истории) ----------------------

    def infer_profile_from_history(self):
        user_msgs = [m["content"] for m in self.messages if m["role"] == "user"]
        items, usage = infer_from_history(self._client, self.model, user_msgs)
        self.profile.upsert(items, source="history")
        if usage:
            u = tok.Usage.from_api(usage)
            self.cumulative_prompt += u.prompt_tokens
            self.cumulative_completion += u.completion_tokens
            self.cumulative_cost += u.cost_usd()
        if self.state == "profile" and self._profile_ready():
            self._set_state("app_intake")
        return items

    # --- снимки ----------------------------------------------------------

    def memory_snapshot(self) -> MemorySnapshot:
        return MemorySnapshot(
            kb=self.kb.all(), working=self.working.all(),
            short_term=self.messages[1:], profile=self.profile.all())

    # --- ход диалога ----------------------------------------------------

    def ask(self, text: str) -> TurnResult:
        new_user = {"role": "user", "content": text}
        message_tokens = tok.estimate_tokens(text)
        prev_state = self.state

        # Захват данных из реплики (по правилам) — для памяти/панелей и чтобы агент
        # видел собранное. На ПЕРЕХОД этапа это не влияет: этап определяет сам агент.
        if not self.training:
            self.working.upsert(mem.route_rules(self.state, text))
            self.profile.upsert(profile_rules(text), source="chat")

        snap = self.memory_snapshot()
        payload = mem.build_payload(
            self.messages[0], self.state, self.training, snap, new_user, self.keep_last)
        payload_estimate = tok.estimate_messages_tokens(payload)
        if payload_estimate > self.max_context_tokens:
            raise tok.ContextOverflowError(
                payload_estimate, self.max_context_tokens, 0)

        self.messages.append(new_user)
        self._store.append_message(self.session_id, self.active_branch_id, "user", text)

        result = self._client.chat(payload, model=self.model, temperature=self.temperature)
        reply = result.content
        usage = tok.Usage.from_api(result.usage)
        cost = usage.cost_usd()

        # ⛔ ПРОВЕРКА ИНВАРИАНТОВ (двойная защита): валидатор смотрит, не РЕКОМЕНДУЕТ
        # ли ответ нарушение. Если да — одна корректирующая перегенерация (отказ).
        inv_violations, inv_tokens = [], 0
        ids, vusage = inv.check_reply(self._client, self.model, reply)
        if vusage:
            vu = tok.Usage.from_api(vusage)
            inv_tokens += vu.total_tokens; cost += vu.cost_usd()
        if ids:
            inv_violations = inv.titles(ids)
            fix_payload = payload + [{"role": "system", "content": inv.correction_note(ids)}]
            r2 = self._client.chat(fix_payload, model=self.model, temperature=self.temperature)
            reply = r2.content
            u2 = tok.Usage.from_api(r2.usage)
            cost += u2.cost_usd()
            usage.prompt_tokens += u2.prompt_tokens
            usage.completion_tokens += u2.completion_tokens

        # ЭТАП ОПРЕДЕЛЯЕТ АГЕНТ: извлекаем метку <<STAGE:id>>; вырезаем её из текста.
        agent_stage = mem.parse_stage_tag(reply)
        reply = mem.strip_stage_tag(mem.strip_advance_marker(reply))
        self.messages.append({"role": "assistant", "content": reply})
        self._store.append_message(self.session_id, self.active_branch_id, "assistant", reply)

        self.cumulative_prompt += usage.prompt_tokens
        self.cumulative_completion += usage.completion_tokens
        self.cumulative_cost += cost

        # ЯВНЫЙ роутинг в память (профиль всегда; домен — по этапу/обучению)
        route = mem.route(self._client, self.model, self.state, self.training,
                          text, reply, snap.kb, snap.working)
        self.profile.upsert(route.profile, source="chat")
        self.kb.upsert(route.kb, source_session=self.session_id)
        self.working.upsert(route.working)

        route_tokens, route_cost = 0, 0.0
        if route.usage:
            u = tok.Usage.from_api(route.usage)
            route_cost = u.cost_usd()
            route_tokens = u.total_tokens
            self.cumulative_prompt += u.prompt_tokens
            self.cumulative_completion += u.completion_tokens
            self.cumulative_cost += route_cost

        # ПЕРЕХОД ОПРЕДЕЛЯЕТ АГЕНТ: берём этап из метки <<STAGE:id>> его ответа.
        # Клампим к ±1 (без перескоков). В обучении задача на паузе.
        transitioned = False
        if not self.training and agent_stage in sm.TASK_STATES:
            target = sm.step_toward(self.state, agent_stage)
            if target != self.state:
                self._set_state(target)
            transitioned = self.state != prev_state

        sent = sum(1 for m in payload if m["role"] != "system")
        after = self.memory_snapshot()
        return TurnResult(
            reply=reply, message_tokens=message_tokens,
            prompt_tokens=usage.prompt_tokens,
            completion_tokens=usage.completion_tokens,
            total_tokens=usage.total_tokens, cost_usd=cost,
            cumulative_prompt=self.cumulative_prompt,
            cumulative_completion=self.cumulative_completion,
            cumulative_cost=self.cumulative_cost,
            keep_last=self.keep_last, payload_estimate=payload_estimate,
            sent_messages=sent,
            state=self.state, prev_state=prev_state, transitioned=transitioned,
            step=sm.step_number(self.state), total_steps=sm.total_steps(),
            expected_action=sm.expected_action(self.state),
            stage_missing=self.stage_missing(), training=self.training,
            profile_count=len(after.profile), kb_count=len(after.kb),
            working_count=len(after.working),
            short_count=min(self.keep_last, len(after.short_term)),
            route=route.to_dict(), route_tokens=route_tokens, route_cost=route_cost,
            active_task_id=self.active_task_id,
            invariant_violations=inv_violations, invariant_tokens=inv_tokens)

    @property
    def turn_count(self) -> int:
        return sum(1 for m in self.messages if m["role"] == "user")
