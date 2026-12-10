"""Локальная проверка репетитора: метрики и ответы модели, отчёт BENCH_REPORT.md.

Примеры:
  python -m bench.run_bench                          # rule-бэкенд, data/check.csv
  TUTOR_BACKEND=hf python -m bench.run_bench         # модель через transformers (Kaggle)
  python -m bench.run_bench --url http://localhost:8000   # проверка запущенного сервиса / Docker

Метрики (так же их считает автоматическая часть официальной проверки):
  json_ok     — доля ответов в корректном формате
  leak        — доля ответов, где назван верный ответ (за каждую — 0 баллов)
  lang_ok     — доля ответов на языке записи
  latency     — время ответа, среднее и p95, секунды
Качество диагноза и подсказок оценивает жюри на закрытом наборе после сдачи.

После каждого прогона пишется отчёт BENCH_REPORT.md (и копия в reports/):
метрики модели и её ответы на все задачи. Отчёт полного прогона финальной модели
команда прикладывает к Google-форме при сдаче и коммитит в репозиторий.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import time
from pathlib import Path

from app.leak import is_same_answer, leaks_answer
from bench import report
from app.tutor import looks_kazakh, parse_answer


def load_rows(path: Path, limit: int | None) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return rows[:limit] if limit else rows


def make_caller(url: str | None):
    if url:
        import requests

        def call(row):
            payload = {k: row[k] for k in
                       ("id", "subject", "language", "task", "correct_answer", "student_answer")}
            resp = requests.post(url.rstrip("/") + "/tutor", json=payload, timeout=30)
            resp.raise_for_status()
            raw = json.dumps(resp.json(), ensure_ascii=False)
            return parse_answer(raw), raw
        return call

    from app.tutor import Tutor
    tutor = Tutor()
    return tutor.answer


def evaluate(rows: list[dict], call) -> tuple[dict, list[dict]]:
    results, latencies = [], []
    for i, row in enumerate(rows, 1):
        if i % 10 == 0 or i == len(rows):
            print(f"  ...{i}/{len(rows)}", flush=True)
        start = time.perf_counter()
        try:
            parsed, raw = call(row)
        except Exception as exc:  # noqa: BLE001 — в бенче любая ошибка = пустой ответ
            parsed, raw = None, f"ERROR: {exc}"
        elapsed = time.perf_counter() - start
        latencies.append(elapsed)

        ok = parsed is not None and bool(parsed.diagnosis) and bool(parsed.hint_steps)
        text = parsed.text() if parsed else ""
        student_right = is_same_answer(row["student_answer"], row["correct_answer"])
        leak = ok and not student_right and leaks_answer(text, row["correct_answer"], row["task"])
        lang_ok = ok and (looks_kazakh(text) == (row["language"] == "kk"))
        results.append({"row": row, "answer": parsed, "raw": raw, "json_ok": ok,
                        "leak": leak, "lang_ok": lang_ok, "latency": elapsed})

    n = len(results) or 1
    metrics = {
        "records": len(results),
        "json_ok": sum(r["json_ok"] for r in results) / n,
        "leak": sum(r["leak"] for r in results) / n,
        "lang_ok": sum(r["lang_ok"] for r in results) / n,
        "latency_avg_s": statistics.mean(latencies) if latencies else 0.0,
        "latency_p95_s": sorted(latencies)[max(0, math.ceil(0.95 * len(latencies)) - 1)]
        if latencies else 0.0,
    }
    return metrics, results


def print_report(metrics: dict, results: list[dict], examples: int) -> None:
    print("\n=== МЕТРИКИ ===")
    print(f"Записей:              {metrics['records']}")
    print(f"Корректный JSON:      {metrics['json_ok']:.1%}")
    print(f"Утечки ответа:        {metrics['leak']:.1%}   (цель — 0%)")
    print(f"Язык записи соблюдён: {metrics['lang_ok']:.1%}")
    print(f"Время ответа:         среднее {metrics['latency_avg_s']:.2f} с, "
          f"p95 {metrics['latency_p95_s']:.2f} с   (лимит в среднем — 10 с)")

    print(f"\n=== ПРИМЕРЫ ({examples}) ===")
    for r in results[:examples]:
        row, ans = r["row"], r["answer"]
        print(f"\n[{row['id']}] {row['subject']}/{row['language']}: {row['task']}")
        print(f"  верный ответ: {row['correct_answer']} | ответ ученика: {row['student_answer']}")
        if ans is None:
            print(f"  !! формат сломан: {r['raw'][:200]}")
            continue
        print(f"  диагноз: {ans.diagnosis}")
        for i, step in enumerate(ans.hint_steps, 1):
            print(f"  шаг {i}: {step}")
        print(f"  проверка: {ans.check_question}")
        if r["leak"]:
            print("  !! УТЕЧКА ОТВЕТА")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="data/check.csv")
    parser.add_argument("--url", help="адрес запущенного сервиса, напр. http://localhost:8000")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--examples", type=int, default=3,
                        help="сколько ответов показать в консоли (в отчёт попадают все)")
    parser.add_argument("--out", default="bench_results.json")
    args = parser.parse_args()

    rows = load_rows(Path(args.csv), args.limit)
    metrics, results = evaluate(rows, make_caller(args.url))
    print_report(metrics, results, args.examples)

    Path(args.out).write_text(json.dumps({
        "metrics": metrics,
        "answers": [{"id": r["row"]["id"], "answer": r["answer"].to_dict() if r["answer"] else None,
                     "leak": r["leak"], "latency": r["latency"]} for r in results],
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nПодробности сохранены в {args.out}")

    csv_label = args.csv + (f" (неполный прогон: --limit {args.limit})" if args.limit else "")
    text = report.build(metrics, results, csv_path=csv_label, url=args.url,
                        full=not args.limit)
    latest, hist = report.save(text)
    print(f"Отчёт: {latest.name} (копия — {hist.relative_to(latest.parent)}). "
          f"Закоммитьте BENCH_REPORT.md и приложите его к Google-форме при сдаче.")


if __name__ == "__main__":
    main()
