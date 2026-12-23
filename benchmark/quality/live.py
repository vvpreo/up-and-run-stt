#!/usr/bin/env python3
"""
Замер живой диктовки на работающем сервисе: `WS /v1/realtime`.

Проигрывает аудио в сокет в темпе реального времени (как микрофон) и меряет
то, что видит пользователь:

    first_word_sec   от начала речи во фразе до первого черновика (медиана)
    final_lag_sec    от конца фразы до её окончательного текста (медиана)
    drafts           сколько черновиков пришло
    kept_pct         доля слов последнего черновика фразы, сохранившихся в её
                     финальном тексте (по порядку следования)
    cpu_cores        сколько ядер в среднем занимал контейнер за сессию
                     (если задан --container)

    python benchmark/quality/live.py --url ws://127.0.0.1:9007 --token ... \\
        --model v4_e2e_rnnt --context-ms 320 --container up-and-run-stt

Зависимости: websockets, ffmpeg в PATH.
"""

import argparse
import asyncio
import base64
import json
import re
import statistics
import subprocess
import time
from pathlib import Path

import websockets

ROOT = Path(__file__).resolve().parents[2]
T = "conversation.item.input_audio_transcription."

ap = argparse.ArgumentParser()
ap.add_argument("--url", default="ws://127.0.0.1:9007")
ap.add_argument("--token", default="")
ap.add_argument("--model", required=True)
ap.add_argument("--context-ms", type=int, default=0)
ap.add_argument("--partials", default="", help="true/false; пусто — как решит сервер")
ap.add_argument("--audio", default=str(ROOT / "sample-data" / "Sobolev_Andrey_1_0_00-2_17.ogg"))
ap.add_argument("--seconds", type=int, default=60)
ap.add_argument("--container", default="", help="имя контейнера — для замера CPU")
args = ap.parse_args()


def cpu_usec() -> int:
    if not args.container:
        return 0
    out = subprocess.run(
        ["docker", "exec", args.container, "cat", "/sys/fs/cgroup/cpu.stat"],
        capture_output=True, text=True,
    ).stdout
    m = re.search(r"usage_usec (\d+)", out)
    return int(m.group(1)) if m else 0


def words(text: str) -> list:
    return re.findall(r"\w+", text.lower().replace("ё", "е"))


def lcs(a: list, b: list) -> int:
    """Длина наибольшей общей подпоследовательности слов."""
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b, 1):
            cur.append(prev[j - 1] + 1 if x == y else max(prev[j], cur[j - 1]))
        prev = cur
    return prev[-1]


async def main() -> None:
    pcm = subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-i", args.audio, "-t", str(args.seconds),
         "-ar", "24000", "-ac", "1", "-f", "s16le", "-"],
        capture_output=True, check=True,
    ).stdout
    query = f"intent=transcription&model={args.model}&tentative=true"
    if args.context_ms:
        query += f"&context_ms={args.context_ms}"
    if args.partials:
        query += f"&partials={args.partials}"
    headers = {"Authorization": f"Bearer {args.token}"} if args.token else {}

    started, stopped, first_draft, final_at, last_draft, finals = {}, {}, {}, {}, {}, {}
    drafts = 0
    cpu0, wall0 = cpu_usec(), time.perf_counter()
    async with websockets.connect(f"{args.url}/v1/realtime?{query}", additional_headers=headers, max_size=None) as ws:
        t0 = time.perf_counter()

        async def receive():
            nonlocal drafts
            async for raw in ws:
                e, now = json.loads(raw), time.perf_counter() - t0
                kind, item = e["type"], e.get("item_id")
                if kind == "input_audio_buffer.speech_started":
                    started.setdefault(item, e["audio_start_ms"] / 1000)
                elif kind == "input_audio_buffer.speech_stopped":
                    stopped[item] = e["audio_end_ms"] / 1000
                elif kind == "x.transcription.tentative":
                    drafts += 1
                    first_draft.setdefault(item, now)
                    last_draft[item] = (e["committed"] + " " + e["tentative"]).strip()
                elif kind == T + "completed" and e["transcript"]:
                    final_at[item] = now
                    finals[item] = e["transcript"]

        reader = asyncio.create_task(receive())
        await ws.send(json.dumps({"type": "session.update", "session": {
            "type": "transcription",
            "audio": {"input": {
                "format": {"type": "audio/pcm", "rate": 24000},
                "transcription": {"model": args.model, "language": "ru"},
            }},
        }}))
        step = 24000 * 2 // 10
        for i in range(0, len(pcm), step):
            await ws.send(json.dumps({
                "type": "input_audio_buffer.append",
                "audio": base64.b64encode(pcm[i:i + step]).decode(),
            }))
            # держим темп реального времени по часам, а не по сумме пауз
            await asyncio.sleep(max(0.0, t0 + (i // step + 1) * 0.1 - time.perf_counter()))
        await ws.send(json.dumps({"type": "input_audio_buffer.commit"}))
        await asyncio.sleep(6)
        reader.cancel()
    wall = time.perf_counter() - wall0
    cpu = (cpu_usec() - cpu0) / 1e6

    first = [first_draft[i] - started[i] for i in first_draft if i in started]
    lag = [final_at[i] - stopped[i] for i in final_at if i in stopped]
    kept = total = 0
    for item, draft in last_draft.items():
        if item in finals:
            d, f = words(draft), words(finals[item])
            total += len(d)
            kept += lcs(d, f)
    med = lambda xs: round(statistics.median(xs), 2) if xs else None  # noqa: E731
    print(json.dumps({
        "model": args.model, "context_ms": args.context_ms or "auto", "partials": args.partials or "auto",
        "phrases": len(finals), "drafts": drafts,
        "first_word_sec": med(first), "final_lag_sec": med(lag),
        "kept_pct": round(100 * kept / total) if total else None,
        "cpu_cores": round(cpu / wall, 2) if args.container else None,
    }, ensure_ascii=False))


asyncio.run(main())
