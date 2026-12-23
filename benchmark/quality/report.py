#!/usr/bin/env python3
"""
Считает WER/CER по результатам run.py и печатает сводную таблицу (Markdown).

Нормализация эталона и гипотезы одинаковая: нижний регистр, ё -> е, цифры ->
слова (num2words, если установлен), пунктуация снимается, русские написания
английских слов приводятся к латинице по таблице SberDevices
(word_substitutions.tsv из репозитория GigaAM, MIT): «ютуб» и «youtube» —
одно слово. WER корпусный (сумма правок / сумма слов эталона).

    python benchmark/quality/report.py [--tag base] [--formatted]

`--formatted` дополнительно считает WER с учётом регистра и пунктуации на
наборах, где эталон их содержит (fleurs_*, ruls) — это оценка e2e-голов.
"""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "_localonly" / "bench" / "results"

try:
    from num2words import num2words
except ImportError:  # без num2words цифры остаются цифрами
    num2words = None

_NUM = re.compile(r"\d+")
_PUNCT = re.compile(r"[^\w\s]", re.UNICODE)


def _load_substitutions() -> list:
    """[(русское написание, латиница)], длинные варианты — первыми."""
    path = Path(__file__).with_name("word_substitutions.tsv")
    pairs = []
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if "\t" in line:
                latin, spoken = line.split("\t", 1)
                pairs.append((spoken.strip().lower().replace("ё", "е"), latin.strip().lower()))
    pairs.sort(key=lambda p: -len(p[0]))
    return [(re.compile(rf"(?<!\w){re.escape(a)}(?!\w)"), b) for a, b in pairs]


_SUBS = _load_substitutions()


def _spell(text: str, lang: str) -> str:
    if num2words is None:
        return text

    def repl(m):
        try:
            return " " + num2words(int(m.group()), lang=lang) + " "
        except Exception:
            return m.group()

    return _NUM.sub(repl, text)


def normalize(text: str, lang: str = "ru") -> list:
    text = text.lower().replace("ё", "е")
    text = _spell(text, lang)
    text = " ".join(_PUNCT.sub(" ", text).replace("_", " ").split())
    for pattern, latin in _SUBS:
        text = pattern.sub(latin, text)
    return text.split()


def formatted(text: str, lang: str = "ru") -> list:
    """Слова с регистром; знаки препинания — отдельными токенами."""
    text = text.replace("ё", "е").replace("Ё", "Е").replace("«", '"').replace("»", '"').replace("—", "-")
    return re.findall(r"\w+|[^\w\s]", text, re.UNICODE)


def edits(ref: list, hyp: list) -> int:
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i]
        for j, h in enumerate(hyp, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h)))
        prev = cur
    return prev[-1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="")
    ap.add_argument("--formatted", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="первые N клипов набора (для сравнения на общей подвыборке)")
    args = ap.parse_args()

    table = defaultdict(dict)
    sets = []
    for path in sorted(RESULTS.glob(f"{args.tag or '*'}__*.json")):
        rec = json.loads(path.read_text(encoding="utf-8"))
        tok = formatted if args.formatted else normalize
        lang = "en" if rec["set"].endswith("_en") else "ru"
        e = n = exact = 0
        rows = rec["rows"][: args.limit or None]
        for row in rows:
            ref, hyp = tok(row["ref"], lang), tok(row["hyp"], lang)
            e += edits(ref, hyp)
            n += len(ref)
            exact += ref == hyp
        key = f"{rec['model']} / {rec['mode']}"
        table[key][rec["set"]] = (100 * e / max(n, 1), 100 * exact / max(len(rows), 1), rec["rtf"])
        if rec["set"] not in sets:
            sets.append(rec["set"])

    print("| модель / режим | " + " | ".join(sets) + " | среднее WER |")
    print("|---|" + "---|" * (len(sets) + 1))
    for key, row in table.items():
        cells = [f"{row[s][0]:.2f}" if s in row else "—" for s in sets]
        wers = [row[s][0] for s in sets if s in row]
        print(f"| {key} | " + " | ".join(cells) + f" | {sum(wers) / len(wers):.2f} |")
    print()
    print("Доля клипов без единой ошибки, %:")
    print("| модель / режим | " + " | ".join(sets) + " |")
    print("|---|" + "---|" * len(sets))
    for key, row in table.items():
        print(f"| {key} | " + " | ".join(f"{row[s][1]:.0f}" if s in row else "—" for s in sets) + " |")


if __name__ == "__main__":
    main()
