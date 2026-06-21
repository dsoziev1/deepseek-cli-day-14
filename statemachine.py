#!/usr/bin/env python3
"""Task State Machine (День 13) — формализованное состояние задачи.

Подключение приложения к Auth0 оформлено как ЛИНЕЙНЫЙ конечный автомат. У задачи
в любой момент есть: ЭТАП (state), ТЕКУЩИЙ ШАГ (порядковый номер этапа) и
ОЖИДАЕМОЕ ДЕЙСТВИЕ (expected_action — что агент сейчас спрашивает/делает).

Этапы (строго по порядку):
  profile      — профиль пользователя (уровень/роль, стиль, формат ответов);
  app_intake   — тип приложения: внешний сервис с документацией (дать ссылку/файл/
                 текст) ИЛИ собственное приложение (стек + формат: CLI/desktop/web/
                 mobile);
  provisioning — как пользователи добавляются в приложение: JIT / SCIM / API / вручную;
  setup        — инструкция по подключению/установке;
  testing      — советы по проверке;
  support      — поддержка в будущем (замена сертификатов, новые атрибуты);
  done         — завершено.

ЖЁСТКИЕ переходы: только на СОСЕДНИЙ этап (±1). Нельзя перескакивать. Вперёд —
автоматически, когда данные этапа собраны (или пользователь говорит «дальше» на
этапах-советах); назад — кнопкой. Состояние сохраняется в БД (`sessions.state`),
поэтому после перезапуска агент продолжает с того же этапа.
"""

from __future__ import annotations

import re

TASK_STATES = ("profile", "app_intake", "provisioning",
               "setup", "testing", "support", "done")

# Этапы-«советы»: агент не собирает данные, а выдаёт рекомендации; вперёд с них
# двигаемся по готовности пользователя («дальше / готово»).
ADVICE_STATES = ("setup", "testing", "support")

REQUIRED_PROFILE = ("skill", "style", "format")

STAGE = {
    "profile": {
        "label": "Профиль",
        "expected": "ответьте на вопросы профиля (уровень/роль, стиль общения, "
                    "формат ответов)"},
    "app_intake": {
        "label": "Тип приложения",
        "expected": "выберите тип приложения: «внешний сервис с документацией» "
                    "(дайте ссылку/файл/текст документации) ИЛИ «собственное "
                    "приложение» (укажите стек/язык и формат: CLI / десктоп / веб "
                    "/ мобильное)"},
    "provisioning": {
        "label": "Добавление пользователей",
        "expected": "как пользователи попадают в приложение: JIT / SCIM / API / "
                    "вручную"},
    "setup": {
        "label": "Подключение",
        "expected": "получите и выполните инструкцию по подключению/установке"},
    "testing": {
        "label": "Тестирование",
        "expected": "проверьте подключение по советам и сообщите результат"},
    "support": {
        "label": "Поддержка",
        "expected": "ознакомьтесь с рекомендациями по поддержке (сертификаты, "
                    "новые атрибуты)"},
    "done": {"label": "Завершено", "expected": "—"},
}


def _idx(s: str) -> int:
    return TASK_STATES.index(s) if s in TASK_STATES else -1


def next_state(s: str) -> str:
    i = _idx(s)
    return TASK_STATES[i + 1] if 0 <= i < len(TASK_STATES) - 1 else s


def prev_state(s: str) -> str:
    i = _idx(s)
    return TASK_STATES[i - 1] if i > 0 else s


def can_transition(src: str, dst: str) -> bool:
    """Жёсткое правило: разрешён переход ТОЛЬКО на соседний этап (±1)."""
    i, j = _idx(src), _idx(dst)
    return i >= 0 and j >= 0 and abs(i - j) == 1


def step_toward(current: str, target: str) -> str:
    """Один шаг от current в сторону target (без перескоков). Если агент назвал
    несоседний этап — двигаемся только на 1 (защита от скачков)."""
    i, j = _idx(current), _idx(target)
    if i < 0 or j < 0 or i == j:
        return current
    return TASK_STATES[i + (1 if j > i else -1)]


def step_number(state: str) -> int:
    return _idx(state) + 1


def total_steps() -> int:
    return len(TASK_STATES)


def describe(state: str) -> str:
    return STAGE.get(state, {}).get("label", state)


def expected_action(state: str) -> str:
    return STAGE.get(state, {}).get("expected", "")


# --- условия завершённости этапа (для автоперехода вперёд) ------------------

def stage_missing(state: str, spec: dict, profile_kinds) -> list[str]:
    """Каких данных не хватает, чтобы уйти с этапа вперёд."""
    if state == "profile":
        have = set(profile_kinds)
        return [f for f in REQUIRED_PROFILE if f not in have]
    if state == "app_intake":
        kind = spec.get("app_kind")
        if not kind:
            return ["app_kind"]
        miss = []
        if kind == "external_service" and not spec.get("docs"):
            miss.append("docs")
        if kind == "own_app":
            if not spec.get("stack"):
                miss.append("stack")
            if not spec.get("app_format"):
                miss.append("app_format")
        return miss
    if state == "provisioning":
        return [] if spec.get("provisioning_method") else ["provisioning_method"]
    return []  # advice / done — нет обязательных полей


# Согласие пользователя на переход к следующему этапу.
# ОДНОЗНАЧНЫЕ слова согласия (запасной путь к классификатору route.advance).
# Только то, что почти не бывает уточнением. «давай», «понятно», «хорошо» НЕ
# включаем — они часто предваряют уточнение («понятно, но давай уточним»).
_READY_RE = re.compile(
    r"(дальше|далее|продолж|поехали|погнали|вперёд|вперед|перейд|согласен|"
    r"\bда\b|\bок\b|\bok\b|\bokay\b|\byes\b|\byeah\b|\byep\b|\bsure\b|\bja\b|"
    r"\bsi\b|\bsí\b|\boui\b|\bnext\b|go ahead)",
    flags=re.IGNORECASE | re.UNICODE)


def ready_next(text: str) -> bool:
    """ЗАПАСНОЕ определение явного согласия по словам. Основной сигнал —
    классификатор route.advance (с контекстом этапа, см. memory.py)."""
    return bool(_READY_RE.search(text or ""))


def stage_data_ready(state: str, spec: dict, profile_kinds) -> bool:
    """Собраны ли данные этапа (без учёта согласия). Для этапов-советов и done —
    данных собирать не нужно, считаем готовым."""
    if state in ADVICE_STATES or state == "done":
        return True
    return not stage_missing(state, spec, profile_kinds)


def can_advance(state: str, spec: dict, profile_kinds, user_text: str = "") -> bool:
    """Уйти вперёд на +1 можно, только если этап завершён (данные собраны) И
    пользователь ДАЛ СОГЛАСИЕ на переход. Агент сам этап не перескакивает."""
    if state == "done":
        return False
    return stage_data_ready(state, spec, profile_kinds) and ready_next(user_text)
