#!/usr/bin/env python3
"""
Готовит открытые тестовые наборы для замера качества (WER) и скорости.

Скачивает исходники в `_localonly/bench/raw/` (один раз) и раскладывает
детерминированные подвыборки в `_localonly/bench/<набор>/`:
    NNNN.wav (16 кГц, моно, int16) + manifest.tsv (файл \t эталон)

Наборы:
    golos_crowd     SberDevices Golos, crowd test       — короткие команды, близкий микрофон
    golos_farfield  SberDevices Golos, farfield test    — то же, дальний микрофон
    ruls            Russian LibriSpeech test            — читаная литература, длинные фразы
    fleurs_ru       Google FLEURS ru_ru test            — читаная речь, эталон с пунктуацией
    fleurs_en       Google FLEURS en_us test            — английский

Зависимости (не входят в образ сервиса): pyarrow, soundfile, scipy, numpy.
    python benchmark/quality/prepare_datasets.py [--n 200] [--only fleurs_ru,...]
"""

import argparse
import csv
import io
import random
import tarfile
import urllib.request
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parents[2] / "_localonly" / "bench"
RAW = ROOT / "raw"
HF = "https://huggingface.co"

PARQUET = {
    "golos_crowd": f"{HF}/api/datasets/bond005/sberdevices_golos_10h_crowd/parquet/default/test/0.parquet",
    "golos_farfield": f"{HF}/api/datasets/bond005/sberdevices_golos_100h_farfield/parquet/default/test/0.parquet",
    "ruls": f"{HF}/api/datasets/bond005/rulibrispeech/parquet/default/test/0.parquet",
}
FLEURS = {"fleurs_ru": "ru_ru", "fleurs_en": "en_us"}
SEED = 20261222


def fetch(url: str, dest: Path) -> Path:
    if not dest.exists():
        print(f"  download {url}", flush=True)
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.replace(dest)
    return dest


def to_wav16k(data: bytes) -> np.ndarray:
    audio, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    if sr != 16000:
        audio = resample_poly(audio, 16000, sr).astype(np.float32)
    return audio


def write_set(name: str, items) -> None:
    out = ROOT / name
    out.mkdir(parents=True, exist_ok=True)
    total = 0.0
    with open(out / "manifest.tsv", "w", encoding="utf-8") as mf:
        for i, (data, text) in enumerate(items):
            audio = to_wav16k(data)
            total += len(audio) / 16000
            sf.write(out / f"{i:04d}.wav", audio, 16000, subtype="PCM_16")
            mf.write(f"{i:04d}.wav\t{' '.join(text.split())}\n")
    print(f"{name}: {i + 1} clips, {total / 60:.1f} min", flush=True)


def from_parquet(name: str, n: int):
    import pyarrow.parquet as pq

    table = pq.read_table(fetch(PARQUET[name], RAW / f"{name}_test.parquet"))
    idx = list(range(table.num_rows))
    random.Random(SEED).shuffle(idx)
    picked = 0
    for i in idx:
        row = table.slice(i, 1).to_pylist()[0]
        text = (row["transcription"] or "").strip()
        if not text:
            continue
        yield row["audio"]["bytes"], text
        picked += 1
        if picked >= n:
            return


def from_fleurs(name: str, n: int):
    lang = FLEURS[name]
    short = name.split("_")[1]
    tsv = fetch(f"{HF}/datasets/google/fleurs/resolve/main/data/{lang}/test.tsv", RAW / f"fleurs_{short}_test.tsv")
    tar = fetch(
        f"{HF}/datasets/google/fleurs/resolve/main/data/{lang}/audio/test.tar.gz",
        RAW / f"fleurs_{short}_test.tar.gz",
    )
    # В FLEURS одно предложение начитано несколькими дикторами — берём по
    # одной записи на предложение, чтобы выборка была разнообразной.
    rows, seen = [], set()
    with open(tsv, encoding="utf-8") as f:
        for r in csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            if r[0] in seen:
                continue
            seen.add(r[0])
            rows.append((r[1], r[2]))  # файл, raw_transcription (с пунктуацией)
    random.Random(SEED).shuffle(rows)
    want = dict(rows[:n])
    found = {}
    with tarfile.open(tar) as t:
        for m in t:
            base = Path(m.name).name
            if base in want:
                found[base] = t.extractfile(m).read()
    for fname in sorted(found):
        yield found[fname], want[fname]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200, help="клипов на набор")
    ap.add_argument("--only", default="", help="наборы через запятую (по умолчанию все)")
    args = ap.parse_args()
    names = [s for s in args.only.split(",") if s] or [*PARQUET, *FLEURS]
    for name in names:
        items = from_parquet(name, args.n) if name in PARQUET else from_fleurs(name, args.n)
        write_set(name, items)


if __name__ == "__main__":
    main()
