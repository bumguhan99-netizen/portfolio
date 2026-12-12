"""Recompute the MoguMogu benchmark summaries offline with Python 3.9+."""

import csv
from decimal import Decimal
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
# USD per million tokens, GPT-6.2 Sol Standard, short context.
# https://developers.openai.com/api/docs/models/gpt-6.2-sol
RATES = {
    "ordinary_input": Decimal("2"),
    "write_30m": Decimal("2.50"),
    "write_12h": Decimal("5"),
    "cache_read": Decimal("0.10"),
    "output_total": Decimal("10"),
}
CONFIGS = {
    "V0": ("1600", "default"),
    "V1": ("1600", "low"),
    "V2": ("1280", "default"),
    "V3": ("960", "default"),
}


def rows(name):
    with (HERE / name).open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def check(condition, message):
    if not condition:
        raise ValueError(message)


def timing():
    data = rows("mogumogu-timing.csv")
    check(len(data) == 72, "Expected 72 timing records")
    fields = ("ocr_ms", "server_ms", "detection_ms", "recognition_ms", "grouping_and_gpt_ms")
    summary = {}
    print("Medians (ms):", *fields)
    for name, config in CONFIGS.items():
        group = [r for r in data if r["configuration"] == name]
        indices = sorted(int(r["receipt_index"]) for r in group)
        check(indices == list(range(18)), f"{name}: missing or duplicate receipt")
        for r in group:
            check((r["detection_limit_px"], r["effort"]) == config, f"{name}: settings")
            check(int(r["grouping_and_gpt_ms"]) > int(r["ocr_ms"]), f"{name}: stage order")
        summary[name] = {f: median(int(r[f]) for r in group) for f in fields}
        empty = [int(r["receipt_index"]) for r in group if int(r["item_count"]) == 0]
        print(name, *summary[name].values(), "zero-item indices:", empty)
    for field in ("ocr_ms", "server_ms"):
        base, candidate = summary["V0"][field], summary["V3"][field]
        print(f"{field} reduction: {1 - candidate / base:.2%}")
    print("Names and amounts are absent from the CSV. Agreement requires separate outputs.")


def costs():
    data = rows("mogumogu-costs.csv")
    check(sorted(int(r["call_index"]) for r in data) == list(range(1, 37)), "Call indices")
    totals = dict.fromkeys(RATES, 0)
    for r in data:
        label = f"Call {r['call_index']}"
        check(r["model"] == "gpt-6.2-sol", label + ": model")
        counts = {k: int(r[k]) for k in RATES}
        check(min(counts.values()) >= 0, label + ": negative token count")
        output = counts["output_total"]
        check(0 <= int(r["reasoning_in_output"]) <= output, label + ": reasoning tokens")
        check(sum(counts.values()) == int(r["total_tokens"]), label + ": total tokens")
        check(sum(counts.values()) - output == int(r["input_total"]), label + ": input")
        charges = {k: n * RATES[k] / 1_000_000 for k, n in counts.items()}
        out_cost = charges.pop("output_total")
        in_cost = sum(charges.values())
        for part, value in (("input", in_cost), ("output", out_cost), ("total", in_cost + out_cost)):
            check(value == Decimal(r[f"estimated_{part}_usd"]), label + ": " + part)
        for k in counts:
            totals[k] += counts[k]
    cost = sum(totals[k] * RATES[k] for k in RATES) / 1_000_000
    print("Token counts:", totals)
    print("Input tokens:", sum(totals.values()) - totals["output_total"])
    print(f"Estimated USD: {cost:.6f} for {len(data)} calls, {cost * 1000 / len(data):.2f} per 1,000")


if __name__ == "__main__":
    timing()
    costs()
