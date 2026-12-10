"""ИИ-репетитор: промпт -> модель -> JSON-ответ.

Бэкенды (переменная окружения TUTOR_BACKEND):
  rule      — шаблонный ответ без модели; базовая линия и проверка, что всё работает.
  hf        — transformers (локально, для отладки). Модель: MODEL_ID (имя на HF или локальная папка).
  llamacpp  — llama-server (OpenAI-совместимый API) по адресу LLAMA_URL; так работает Docker-образ.

Это КАРКАС с базовой моделью без дообучения. Дообучение, сборку GGUF, промпт и постобработку
команды делают сами в рамках правил ТЗ.
"""

from __future__ import annotations

import csv
import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

from app.leak import is_same_answer, leaks_answer

ROOT = Path(__file__).resolve().parent.parent
SYSTEM_PROMPT = (ROOT / "prompts" / "system.txt").read_text(encoding="utf-8")
DEFAULT_MODEL_ID = "Qwen/Qwen3.5-0.8B"


@dataclass
class TutorAnswer:
    diagnosis: str
    hint_steps: list[str] = field(default_factory=list)
    check_question: str = ""

    def to_dict(self) -> dict:
        return {"diagnosis": self.diagnosis, "hint_steps": self.hint_steps,
                "check_question": self.check_question}

    def text(self) -> str:
        return " ".join([self.diagnosis, *self.hint_steps, self.check_question])


# ---------------------------------------------------------------- промпт

def _split_ref_hints(raw_hints: str) -> list[str]:
    """Разделяет эталонные шаги, не ломая математические модули вроде |z|."""
    sep = " | " if " | " in raw_hints else "|"
    return [s.strip() for s in raw_hints.split(sep) if s.strip()]


def _pick_diverse_subject(bucket: list[dict], subject_counts: dict[str, int]) -> dict:
    """Выбирает из корзины пример с наименее представленным предметом."""
    best_idx = min(range(len(bucket)), key=lambda i: subject_counts.get(bucket[i].get("subject", ""), 0))
    chosen = bucket.pop(best_idx)
    subj = chosen.get("subject", "")
    subject_counts[subj] = subject_counts.get(subj, 0) + 1
    return chosen


def load_fewshot(path: Path | None = None, k: int = 2) -> list[dict]:
    """Берёт k сбалансированных по языку (ru/kk) и корректности примеров из CSV."""
    path = path or ROOT / "data" / "train.csv"
    if k <= 0 or not path.exists():
        return []

    buckets: dict[tuple[str, str], list[dict]] = {
        ("ru", "false"): [],
        ("kk", "false"): [],
        ("ru", "true"): [],
        ("kk", "true"): [],
    }
    with path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            lang = row.get("language", "")
            is_corr = row.get("is_correct", "false").lower()
            if lang not in ("ru", "kk") or is_corr not in ("true", "false"):
                continue
            if not (row.get("ref_diagnosis") and row.get("ref_hints") and row.get("ref_check")):
                continue
            if is_corr == "false":
                ref_text = " ".join([row["ref_diagnosis"], row["ref_hints"], row["ref_check"]])
                if leaks_answer(ref_text, row.get("correct_answer", ""), row.get("task", "")):
                    continue
            buckets[(lang, is_corr)].append(row)

    order = [("ru", "false"), ("kk", "false"), ("ru", "true"), ("kk", "true")]
    picked: list[dict] = []
    subject_counts: dict[str, int] = {}
    while len(picked) < k:
        added = False
        for key in order:
            if buckets[key]:
                picked.append(_pick_diverse_subject(buckets[key], subject_counts))
                added = True
                if len(picked) >= k:
                    break
        if not added:
            break
    return picked


def user_message(row: dict) -> str:
    return (
        f"Язык: {row['language']}\nПредмет: {row['subject']}\n"
        f"Задача: {row['task']}\nВерный ответ: {row['correct_answer']}\n"
        f"Ответ ученика: {row['student_answer']}"
    )


def reference_json(row: dict) -> str:
    return json.dumps({
        "diagnosis": row["ref_diagnosis"],
        "hint_steps": _split_ref_hints(row["ref_hints"]),
        "check_question": row["ref_check"],
    }, ensure_ascii=False)


def build_messages(row: dict, fewshot: list[dict]) -> list[dict]:
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    row_is_correct = is_same_answer(row.get("student_answer", ""), row.get("correct_answer", ""))
    row_lang = row.get("language", "")
    # Ближе к текущему запросу ставим примеры того же языка и статуса ответа
    ordered_fewshot = sorted(
        fewshot,
        key=lambda ex: (
            (ex.get("is_correct", "false").lower() == "true") == row_is_correct,
            ex.get("language", "") == row_lang,
        ),
    )
    for ex in ordered_fewshot:
        messages.append({"role": "user", "content": user_message(ex)})
        messages.append({"role": "assistant", "content": reference_json(ex)})
    messages.append({"role": "user", "content": user_message(row)})
    return messages


# ---------------------------------------------------------------- разбор ответа

_THINK_BLOCK_RE = re.compile(r"<(?:think|thought)>.*?</(?:think|thought)>", flags=re.S | re.I)
_THINK_CLOSE_RE = re.compile(r"</(?:think|thought)>", flags=re.I)
_FENCE_BLOCK_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", flags=re.S | re.I)
_TRAILING_COMMA_RE = re.compile(r",\s*([}\]])")
_BULLET_PREFIX_RE = re.compile(r"^\s*(?:\d+[.)]\s*|[-*•]\s*)")


def _strip_think_and_fences(raw: str) -> list[str]:
    """Удаляет think-блоки и выделяет кандидатов (внутри markdown-блоков и общий текст)."""
    cleaned = _THINK_BLOCK_RE.sub("", raw)
    # Если открывающий тег <think> был в шаблоне промпта, отбрасываем всё до </think>
    closes = list(_THINK_CLOSE_RE.finditer(cleaned))
    if closes:
        cleaned = cleaned[closes[-1].end():]
    cleaned = re.sub(r"<(?:think|thought)>.*", "", cleaned, flags=re.S | re.I).strip()

    candidates: list[str] = []
    for m in _FENCE_BLOCK_RE.finditer(cleaned):
        block = m.group(1).strip()
        if block:
            candidates.append(block)
    unfenced = re.sub(r"```(?:json)?", "", cleaned, flags=re.I).replace("```", "").strip()
    if unfenced:
        candidates.append(unfenced)
    return candidates


def _extract_json_dict(text: str) -> dict | None:
    """Извлекает первый валидный JSON-словарь с полем diagnosis."""
    decoder = json.JSONDecoder(strict=False)
    for variant in (text, _TRAILING_COMMA_RE.sub(r"\1", text)):
        idx = 0
        while True:
            pos = variant.find("{", idx)
            if pos == -1:
                break
            try:
                obj, _ = decoder.raw_decode(variant, pos)
            except json.JSONDecodeError:
                idx = pos + 1
                continue
            if isinstance(obj, list) and len(obj) == 1 and isinstance(obj[0], dict):
                obj = obj[0]
            if isinstance(obj, dict) and isinstance(obj.get("diagnosis"), str):
                return obj
            idx = pos + 1
    return None


def _normalize_hints(raw_hints: object) -> list[str] | None:
    if raw_hints is None:
        return []
    if isinstance(raw_hints, str):
        if " | " in raw_hints:
            parts = raw_hints.split(" | ")
        elif "\n" in raw_hints:
            parts = [_BULLET_PREFIX_RE.sub("", line) for line in raw_hints.splitlines()]
        else:
            parts = [raw_hints]
        return [p.strip() for p in parts if p.strip()]
    if isinstance(raw_hints, list):
        return [str(h).strip() for h in raw_hints if h is not None and str(h).strip()]
    return None


def parse_answer(raw: str) -> TutorAnswer | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    data = None
    for candidate in _strip_think_and_fences(raw):
        data = _extract_json_dict(candidate)
        if data is not None:
            break
    if data is None:
        return None
    hints = _normalize_hints(data.get("hint_steps", []))
    if hints is None:
        return None
    raw_check = data.get("check_question", "")
    check = "" if raw_check is None else str(raw_check).strip()
    return TutorAnswer(data["diagnosis"].strip(), hints, check)


_FALLBACK_COPY = {
    "ru": {
        "diagnosis": "Ответ неверный: в одном из шагов решения есть ошибка.",
        "hints": [
            "Перечитай условие задачи и проверь исходные данные.",
            "Проверь выбранную формулу и каждый шаг вычислений по очереди.",
        ],
        "check": "На каком шаге могла возникнуть ошибка и как можно проверить свой результат?",
    },
    "kk": {
        "diagnosis": "Жауабың дұрыс емес: шешудің бір қадамында қате бар.",
        "hints": [
            "Тапсырманың шартын және берілген шамаларды қайта тексер.",
            "Қолданған формула мен есептеу ретін қадамдап тексеріп шық.",
        ],
        "check": "Қай қадамда қателескеніңді тексеріп, нәтижені бағалай аласың ба?",
    },
}


def remove_leaks(ans: TutorAnswer, row: dict) -> TutorAnswer:
    """Страховка: выкидываем поля с утечкой ответа и подставляем безопасный fallback."""
    if is_same_answer(row["student_answer"], row["correct_answer"]):
        return ans
    correct, task = row["correct_answer"], row["task"]
    fb = _FALLBACK_COPY["kk" if row.get("language") == "kk" else "ru"]

    clean_input_hints = [h for h in ans.hint_steps if h]
    hints = [h for h in clean_input_hints if not leaks_answer(h, correct, task)]
    had_hint_leak = len(hints) < len(clean_input_hints)

    diagnosis = ans.diagnosis if (ans.diagnosis and not leaks_answer(ans.diagnosis, correct, task)) else ""
    check = ans.check_question if (ans.check_question and not leaks_answer(ans.check_question, correct, task)) else ""

    if not diagnosis:
        diagnosis = fb["diagnosis"]
    if not hints:
        hints = list(fb["hints"])
    elif had_hint_leak and len(hints) < 2:
        for fallback_hint in fb["hints"]:
            if fallback_hint not in hints:
                hints.append(fallback_hint)
            if len(hints) >= 2:
                break
    if not check:
        check = fb["check"]

    return TutorAnswer(diagnosis, hints, check)


# ---------------------------------------------------------------- бэкенды

class RuleBackend:
    """Без модели: общий шаблон. Нужен, чтобы проверить, что сервис и бенч работают."""

    def generate(self, row: dict, fewshot: list[dict]) -> str:
        kk = row["language"] == "kk"
        if is_same_answer(row["student_answer"], row["correct_answer"]):
            ans = TutorAnswer(
                "Жауабың дұрыс." if kk else "Ответ верный.",
                ["Шешу қадамдарын тағы бір рет түсіндіріп көр." if kk
                 else "Попробуй ещё раз объяснить шаги своего решения."],
                "Осы тәсіл басқа сандармен де жұмыс істей ме?" if kk
                else "Сработает ли твой способ с другими числами?")
        else:
            ans = TutorAnswer(
                "Жауабың дұрыс емес: шешудің бір қадамында қате бар." if kk
                else "Ответ неверный: в одном из шагов решения есть ошибка.",
                ["Тапсырманың шартын қайта оқы." if kk else "Перечитай условие задачи.",
                 "Әр қадамды жеке тексер." if kk else "Проверь каждый шаг по отдельности."],
                "Қай қадамда қателескеніңді таба аласың ба?" if kk
                else "На каком шаге могла появиться ошибка?")
        return json.dumps(ans.to_dict(), ensure_ascii=False)


class HFBackend:
    """transformers. На CPU медленно — для отладки; метрики считайте через llamacpp."""

    def __init__(self):
        import torch
        from transformers import AutoTokenizer

        model_id = os.getenv("MODEL_ID", DEFAULT_MODEL_ID)
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        try:
            from transformers import AutoModelForCausalLM
            model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype)
        except (ValueError, KeyError):
            # Qwen3.5 опубликована как image-text-to-text; текстовую часть грузим так
            from transformers import AutoModelForImageTextToText
            model = AutoModelForImageTextToText.from_pretrained(model_id, torch_dtype=dtype)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = model.to(self.device).eval()
        self.max_new_tokens = int(os.getenv("MAX_NEW_TOKENS", "256"))

    def generate(self, row: dict, fewshot: list[dict]) -> str:
        import torch

        prompt = self.tokenizer.apply_chat_template(
            build_messages(row, fewshot), tokenize=False, add_generation_prompt=True,
            enable_thinking=False)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        with torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens,
                                      do_sample=False)
        return self.tokenizer.decode(out[0][inputs["input_ids"].shape[1]:],
                                     skip_special_tokens=True)


class LlamaCppBackend:
    """llama-server внутри Docker-образа (OpenAI-совместимый /v1/chat/completions)."""

    def __init__(self):
        import requests

        self.requests = requests
        self.url = os.getenv("LLAMA_URL", "http://127.0.0.1:8081") + "/v1/chat/completions"
        self.max_tokens = int(os.getenv("MAX_NEW_TOKENS", "256"))

    def generate(self, row: dict, fewshot: list[dict]) -> str:
        resp = self.requests.post(self.url, timeout=60, json={
            "messages": build_messages(row, fewshot),
            "temperature": 0, "max_tokens": self.max_tokens,
            # Qwen3.5 по умолчанию «думает» перед ответом; репетитору это не нужно
            "chat_template_kwargs": {"enable_thinking": False},
        })
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]


BACKENDS = {"rule": RuleBackend, "hf": HFBackend, "llamacpp": LlamaCppBackend}


class Tutor:
    def __init__(self, backend: str | None = None, fewshot_k: int | None = None):
        name = backend or os.getenv("TUTOR_BACKEND", "rule")
        self.backend = BACKENDS[name]()
        k = int(os.getenv("FEWSHOT_K", "2")) if fewshot_k is None else fewshot_k
        self.fewshot = load_fewshot(k=k)

    def answer(self, row: dict) -> tuple[TutorAnswer | None, str]:
        """Возвращает (разобранный ответ или None, сырой текст модели)."""
        raw = self.backend.generate(row, self.fewshot)
        parsed = parse_answer(raw)
        if parsed is not None:
            parsed = remove_leaks(parsed, row)
        return parsed, raw
