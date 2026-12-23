#!/usr/bin/env python3
"""
Прогоняет модели сервиса по тестовым наборам и сохраняет гипотезы и время.

Работает в одном процессе с движком сервиса (тот же код, что в образе), без
HTTP. Наборы готовит prepare_datasets.py. Результат — JSON с гипотезой и
временем на каждый клип; WER считает report.py.

    MODEL_CACHE_DIR=_localonly/models python benchmark/quality/run.py \
        --models v3_e2e_ctc,v4_e2e_ctc --sets golos_crowd,fleurs_ru --tag base

Потоковый режим (только v4): `--stream 160,320,640` — в результат идёт
итоговая гипотеза потока. Звук отдаётся потоку одним куском: энкодер сам
режет его на шаги заданного размера, и токены получаются те же, что при
подаче пакетами по 100 мс (проверено сверкой), а считается в разы быстрее.
`--packets` подаёт звук пакетами по 100 мс, как от микрофона, — так меряется
реальная цена потока по времени (RTF).
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT / "_localonly" / "bench"

ap = argparse.ArgumentParser()
ap.add_argument("--models", required=True)
ap.add_argument("--sets", default="golos_crowd,golos_farfield,ruls,fleurs_ru,fleurs_en")
ap.add_argument("--tag", default="run")
ap.add_argument("--threads", type=int, default=0, help="потоков инференса (0 = все ядра)")
ap.add_argument("--limit", type=int, default=0, help="клипов на набор (0 = все)")
ap.add_argument("--stream", default="", help="шаги потокового режима, мс, через запятую")
ap.add_argument("--packets", action="store_true", help="поток: подавать звук пакетами по 100 мс")
ap.add_argument("--variant", default="", help="суффикс весов, напр. .int8")
args = ap.parse_args()

os.environ.setdefault("MODEL_CACHE_DIR", str(ROOT / "_localonly" / "models"))
os.environ.setdefault("VAD_MODEL_PATH", str(ROOT / "_localonly" / "models" / "vad" / "silero_vad.onnx"))
os.environ.setdefault("DEVICE", "cpu")
os.environ["INFERENCE_BACKEND"] = "onnx"
os.environ["GIGAAM_MODELS"] = args.models
os.environ["LOG_LEVEL"] = "WARNING"
if args.threads:
    os.environ["OMP_NUM_THREADS"] = str(args.threads)
if args.variant:
    os.environ["GIGAAM_ONNX_VARIANT"] = args.variant
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402

from src.asr.factory import create_asr_model  # noqa: E402


def clips(name: str):
    lines = (BENCH / name / "manifest.tsv").read_text(encoding="utf-8").splitlines()
    for line in lines[: args.limit or None]:
        fname, ref = line.split("\t", 1)
        audio, sr = sf.read(BENCH / name / fname, dtype="float32")
        assert sr == 16000
        yield fname, ref, audio


def run_offline(model, audio) -> str:
    return model.transcribe(audio, "transcribe", None, False, "text")


def run_stream(model, audio, ctx: int) -> str:
    stream = model.open_stream(ctx)
    step = 1600 if args.packets else len(audio)
    for i in range(0, len(audio), step):
        stream.feed(audio[i:i + step], final=i + step >= len(audio))
    return stream.text


out_dir = BENCH / "results"
out_dir.mkdir(parents=True, exist_ok=True)
modes = [("offline", None)] if not args.stream else [(f"stream{c}", int(c)) for c in args.stream.split(",")]

for name in args.models.split(","):
    model = create_asr_model(name)
    t0 = time.perf_counter()
    model.ensure_model_loaded()
    load_sec = time.perf_counter() - t0
    run_offline(model, np.zeros(16000, dtype=np.float32))  # прогрев
    for mode, ctx in modes:
        for ds in args.sets.split(","):
            rows, audio_sec, infer_sec = [], 0.0, 0.0
            for fname, ref, audio in clips(ds):
                t = time.perf_counter()
                hyp = run_offline(model, audio) if ctx is None else run_stream(model, audio, ctx)
                dt = time.perf_counter() - t
                audio_sec += len(audio) / 16000
                infer_sec += dt
                rows.append({"file": fname, "ref": ref, "hyp": hyp, "sec": round(dt, 4),
                             "audio_sec": round(len(audio) / 16000, 3)})
            rec = {
                "model": name + args.variant, "mode": mode, "set": ds, "threads": args.threads,
                "clips": len(rows), "audio_sec": round(audio_sec, 1), "infer_sec": round(infer_sec, 1),
                "rtf": round(infer_sec / audio_sec, 4), "load_sec": round(load_sec, 1), "rows": rows,
            }
            path = out_dir / f"{args.tag}__{name}{args.variant}__{mode}__{ds}.json"
            path.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
            print(f"{name}{args.variant} {mode} {ds}: {len(rows)} clips, rtf={rec['rtf']}", flush=True)
