#!/usr/bin/env python3
"""
Замер скорости и памяти одной модели — в отдельном процессе на модель, чтобы
RSS был честным. Запускать на свободной машине.

    .venv/bin/python benchmark/quality/speed.py --model v4_e2e_ctc --threads 6
    .venv/bin/python benchmark/quality/speed.py --all --threads 6      # все модели по очереди

Печатает одну JSON-строку на модель:
    load_sec        время загрузки модели
    rss_loaded_mb   RSS процесса после загрузки и прогрева
    rss_peak_mb     пик RSS после всех прогонов
    rtf_5s/20s      время / длительность на отрезках 5 и 20 с (медиана из 5)
    rtf_long        то же на всём 137-секундном семпле (нарезка по VAD)
    stream          для v4: на шаг 160/320/640 мс — среднее и p95 время шага,
                    RTF потока (доля реального времени, занятая моделью)
"""

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ALL = ["v3_ctc", "v3_e2e_ctc", "v3_rnnt", "v3_e2e_rnnt", "v4_ctc", "v4_e2e_ctc", "v4_rnnt", "v4_e2e_rnnt"]

ap = argparse.ArgumentParser()
ap.add_argument("--model")
ap.add_argument("--all", action="store_true")
ap.add_argument("--threads", type=int, default=0)
ap.add_argument("--variant", default="")
args = ap.parse_args()

if args.all:
    for name in ALL:
        subprocess.run(
            [sys.executable, __file__, "--model", name, "--threads", str(args.threads), "--variant", args.variant],
            check=False,
        )
    sys.exit(0)

os.environ.setdefault("MODEL_CACHE_DIR", str(ROOT / "_localonly" / "models"))
os.environ.setdefault("VAD_MODEL_PATH", str(ROOT / "_localonly" / "models" / "vad" / "silero_vad.onnx"))
os.environ.setdefault("DEVICE", "cpu")
os.environ.update(INFERENCE_BACKEND="onnx", GIGAAM_MODELS=args.model, LOG_LEVEL="WARNING")
if args.threads:
    os.environ["OMP_NUM_THREADS"] = str(args.threads)
if args.variant:
    os.environ["GIGAAM_ONNX_VARIANT"] = args.variant
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import psutil  # noqa: E402

from src.asr.factory import create_asr_model  # noqa: E402
from src.utils.audio import load_audio_from_path  # noqa: E402

proc = psutil.Process()
rss = lambda: round(proc.memory_info().rss / 2**20)  # noqa: E731

audio = load_audio_from_path(str(ROOT / "sample-data" / "Sobolev_Andrey_1_0_00-2_17.ogg"))
model = create_asr_model(args.model)
t0 = time.perf_counter()
model.ensure_model_loaded()
load_sec = time.perf_counter() - t0


def timed(clip, n=5):
    runs = []
    for _ in range(n):
        t = time.perf_counter()
        model.transcribe(clip, "transcribe", None, False, "text")
        runs.append(time.perf_counter() - t)
    return round(statistics.median(runs) / (len(clip) / 16000), 4)


timed(audio[: 5 * 16000], 2)  # прогрев
out = {
    "model": args.model + args.variant,
    "threads": args.threads,
    "load_sec": round(load_sec, 1),
    "rss_loaded_mb": rss(),
    "rtf_5s": timed(audio[: 5 * 16000]),
    "rtf_20s": timed(audio[: 20 * 16000]),
    "rtf_long": timed(audio, 2),
}

if hasattr(model, "open_stream"):
    out["stream"] = {}
    clip = audio[: 40 * 16000]
    for ctx in (160, 320, 640):
        stream = model.open_stream(ctx)
        packet = ctx * 16          # звук приходит ровно по шагу
        steps = []
        for i in range(0, len(clip), packet):
            t = time.perf_counter()
            stream.feed(clip[i:i + packet], final=i + packet >= len(clip))
            steps.append(time.perf_counter() - t)
        steps = steps[2:]
        out["stream"][ctx] = {
            "step_ms_mean": round(1000 * statistics.mean(steps), 1),
            "step_ms_p95": round(1000 * float(np.percentile(steps, 95)), 1),
            "rtf": round(sum(steps) / (len(steps) * ctx / 1000), 3),
        }

out["rss_peak_mb"] = rss()
print(json.dumps(out, ensure_ascii=False), flush=True)
