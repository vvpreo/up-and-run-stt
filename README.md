# up-and-run-stt — local STT service (GigaAM, CPU) with an OpenAI-compatible API

A local speech-to-text service built on the **GigaAM** models (SberDevices, MIT)
for **Russian** — and, with the default GigaAM-v4 model, **English** — packaged as
a single self-contained Docker service with an **OpenAI-compatible HTTP API**.

The codebase started as a fork of [`haiodo/oaitt`](https://github.com/haiodo/oaitt)
(MIT). Only the **GigaAM Native** engine for CPU was kept; the MLX / WhisperX /
Transformers variants were removed as unnecessary.

> **Russian quality is the priority.** The default model is GigaAM-v4
> (`v4_e2e_rnnt`); its measurements against v3, including English, are in
> [`docs/V4_EVALUATION.md`](docs/V4_EVALUATION.md). The older v3 measurements live
> in [`docs/RU_QUALITY.md`](docs/RU_QUALITY.md). The GPU images still default to
> `v3_e2e_ctc`: v4 has not been verified on a GPU yet.

---

## Quick start

Nothing to clone and nothing to build — the image is on Docker Hub as
[`vvpreo/up-and-run-stt`](https://hub.docker.com/r/vvpreo/up-and-run-stt), for
both `linux/amd64` and `linux/arm64`:

```bash
docker run -d --name up-and-run-stt \
  -p 9007:9007 \
  -v gigaam-models:/app/data \
  -e AUTH_TOKEN=change-me \
  -e GIGAAM_MODELS=v4_e2e_rnnt \
  -e DEFAULT_LANGUAGE=ru \
  -e MODEL_IDLE_TIMEOUT=0 \
  -e VAD_CHUNKING=true \
  -e MAX_UPLOAD_MB=200 \
  -e MAX_PENDING_REQUESTS=8 \
  -e LOG_LEVEL=INFO \
  --restart unless-stopped \
  vvpreo/up-and-run-stt:latest
```

What the flags do, since only the first three are strictly required:

| Flag | Why it matters |
|---|---|
| `-v gigaam-models:/app/data` | **Do not skip this.** Model weights are not baked into the image — they are downloaded on first start. Without a volume they land inside the container and are re-downloaded from scratch every time it is recreated. |
| `-e AUTH_TOKEN=change-me` | Enables Bearer authorization on the transcription endpoints. Leave it unset and **the API is open to anyone who can reach the port**. |
| `-e GIGAAM_MODELS=v4_e2e_rnnt` | Which models the instance serves, comma-separated; the first is the default. A model costs ~1.4–1.7 GB of RAM. `v4_e2e_rnnt` is GigaAM-v4 (Russian + English); the v3 names are still available — see [Model variants](#model-variants). |
| `-e MODEL_IDLE_TIMEOUT=0` | Never unload the model, so the first request after a pause is not slow. |
| `-e VAD_CHUNKING=true` | Split long audio at speech pauses instead of on a fixed grid, and skip silence. |
| `-e MAX_UPLOAD_MB` / `MAX_PENDING_REQUESTS` | Upload cap (`413` above it) and concurrency cap (`429` above it). |

Every value shown above is already the default, so the short form below behaves
identically — they are spelled out to show what is worth changing. The full list
is in [Configuration](#configuration-environment-variables).

```bash
docker run -d -p 9007:9007 -v gigaam-models:/app/data \
  -e AUTH_TOKEN=change-me vvpreo/up-and-run-stt:latest
```

**First start downloads the model weights** (~915 MB for the default model) from
[vvpreo/gigaam-v4-onnx](https://huggingface.co/vvpreo/gigaam-v4-onnx) (v3 models
come from [vvpreo/gigaam-v3-onnx](https://huggingface.co/vvpreo/gigaam-v3-onnx)), so it takes
a few minutes; every later start is instant because the volume persists. Follow it
with `docker logs -f up-and-run-stt`.

Readiness check:

```bash
curl -s http://localhost:9007/health | python3 -m json.tool
```

Expected: `"model_loaded": true`, `"engine": "gigaam"`.

First transcription:

```bash
curl -s http://localhost:9007/v1/audio/transcriptions \
  -H "Authorization: Bearer change-me" \
  -F "file=@audio.ogg" -F "response_format=text"
```

Available tags: `latest`, plus `X.Y.Z` / `X.Y` / `X` — pin as tightly as you like.
The image is **~0.7 GB** (inference on ONNX Runtime, no PyTorch). For NVIDIA GPUs
there are separate `cuda12` / `cuda13` tags — see [GPU variants](#gpu-variants-cuda-12-and-cuda-13).

### GPU variants (CUDA 12 and CUDA 13)

The same service and the same ONNX engine, with inference on the GPU
(`CUDAExecutionProvider`). These are **separate images**, built from
`Dockerfile.cuda`; the CPU image is not affected. Two variants are published,
and which one you need is decided by your GPU and driver:

| Tag | CUDA | Minimum driver | GPUs | Arch |
|---|---|---|---|---|
| `cuda12`, `X.Y.Z-cuda12` | 12.8 | 525 | **Pascal and newer**: GTX 10xx / 16xx, RTX 20 / 30 / 40 / 50, P100, V100, T4, A/H series | amd64 |
| `cuda13`, `X.Y.Z-cuda13` | 13.0 | 580 | **Turing and newer**: RTX 20 / 30 / 40 / 50, T4, A/H series, DGX Spark (GB10) | amd64, arm64 |

There is deliberately no bare `cuda` tag: the CUDA generation is dictated by the
hardware, so pick it explicitly. If your card is a GTX 10xx or otherwise older
than Turing, `cuda13` cannot work at all (CUDA 13 dropped Pascal and Volta), and
`cuda12` is the one. If you have a DGX Spark or another arm64 host, only
`cuda13` exists. For everything in between both work; `cuda13` is the current
line. Requirements on the host: the NVIDIA driver and the NVIDIA Container
Toolkit (`--gpus all`). Each image is 4–6 GB, almost all of it the CUDA / cuDNN
runtime.

```bash
docker run -d --name up-and-run-stt-cuda \
  --gpus all --ipc=host \
  -p 9007:9007 \
  -v gigaam-models:/app/data \
  -e AUTH_TOKEN=change-me \
  -e GIGAAM_MODELS=v3_e2e_ctc,v3_e2e_rnnt \
  -e CUDA_MEM_LIMIT_MB=4096 \
  --restart unless-stopped \
  vvpreo/up-and-run-stt:cuda13      # or :cuda12
```

| Flag / variable | Why it matters |
|---|---|
| `--gpus all` | Without it the container sees no GPU and, because the images set `DEVICE=cuda`, refuse to start instead of silently running on the CPU. |
| `DEVICE` | `cuda` (image default), `cpu`, or `auto` (CUDA if usable, otherwise CPU). |
| `CUDA_MEM_LIMIT_MB` | GPU memory budget for the ASR models, in MB (`0` = no cap); it is split evenly between the models in `GIGAAM_MODELS`, because ONNX Runtime caps each session separately. Mandatory on machines with unified memory (DGX Spark): there GPU allocations are invisible to Docker's cgroup limits, and running out of memory hangs the host rather than failing the process. On a 4 GB card use ~3200 for two models. |
| `GIGAAM_MODELS` | On a 4 GB card keep just `v3_e2e_ctc`: both models fit (~2.1 GB), but RNNT is not worth it on small hosts — its per-frame decoder runs on the CPU and costs several times more per phrase. |

`/health` reports the effective device (`"device": "cuda"`). The weights volume
is the same as for the CPU image (fp32 ONNX; do not use the `.int8` variant on
CUDA).

If it does not start, the log tells you which of the three usual causes it is:

- `DEVICE=cuda but the ONNX session fell back to CPU` — the container has no
  usable GPU: `--gpus all` is missing, the Container Toolkit is not installed, or
  the driver is too old for this CUDA generation.
- `CUDA failure 804: forward compatibility was attempted on non supported HW` —
  an image that still carries NVIDIA's forward-compat package on a GeForce card.
  The published images have it removed; if you rebuilt from a modified
  Dockerfile, delete `/usr/local/cuda/compat`.
- `no kernel image is available for execution on the device` — the GPU is older
  than this CUDA generation supports: switch to `cuda12`.

**What has been verified on real GPUs:** `cuda13` on a DGX Spark (GB10, arm64,
driver 580) and `cuda12` on a GTX 1050 Ti (amd64, driver 535). `cuda13` on an amd64
GPU has only been built and run in CPU mode so far; the CI runners have no GPU,
so every image is tested there with `DEVICE=auto`, which exercises everything
except the CUDA provider itself. Reports from other cards are welcome.

Measured numbers (DGX Spark GB10 and a GTX 1050 Ti) are in
[`docs/SPARK_BENCHMARK.md`](docs/SPARK_BENCHMARK.md): on the Spark a 137 s clip
transcribes in 0.53 s (~260× realtime), a live-dictation phrase takes ~35 ms and
end-of-phrase latency stays at ~0.1 s up to 40 concurrent sessions; on the 1050 Ti
the same clip takes 2.1 s and 1–10 sessions behave like on the Spark, the six CPU
cores of the laptop being the limit. Operational notes for the Spark are in
[`docs/SPARK.md`](docs/SPARK.md).

From source: `./build.sh --cuda13` / `./build.sh --cuda12`, or
`docker compose --profile cuda13 up -d up-and-run-stt-cuda13` (likewise `cuda12`);
the profiles share port 9007 with the CPU service, so run one at a time. Both
variants come from one `Dockerfile.cuda` through build arguments (base image and
where `onnxruntime-gpu` is taken from: PyPI ships the CUDA 13 build, the CUDA 12
build comes from the ONNX Runtime feed). The image installs the same `uv.lock`
as the CPU one and then swaps `onnxruntime` for the pinned `onnxruntime-gpu`; the
two packages are mutually exclusive, which is why the swap lives in the
Dockerfile rather than in an extra.

### Running from source

Only needed if you intend to modify the service. `docker-compose.yml` builds the
image locally, and all configuration lives in its `environment` block, each
variable commented; there is no separate `.env`.

```bash
docker compose up -d          # build (first time) + run
docker compose logs -f
```

Dependencies are managed with [uv](https://docs.astral.sh/uv/): `pyproject.toml`
declares them and `uv.lock` pins the exact resolution, including transitive
packages. The lock is universal — one resolution covers both `linux/amd64` and
`linux/arm64`, so both architectures of the published image install identical
versions. The Docker build runs `uv sync --frozen`, which fails rather than
silently re-resolving if the lock has drifted from `pyproject.toml`. To upgrade:
`uv lock --upgrade`, rebuild, run the tests.

The weights mirror is a conversion of the official checkpoints
(`scripts/convert_onnx.py`); override it with `GIGAAM_ONNX_BASE_URL` to serve them
from your own host. The PyTorch variant, used for weight conversion and quality
cross-checks, is `Dockerfile.torch`.

The service listens on `0.0.0.0:9007`, so it is reachable from other hosts on the
network and from other containers. It comes back up after a reboot
(`restart: unless-stopped`).

---

## API

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/v1/audio/transcriptions` | OpenAI-compatible (field `file`). For the OpenAI SDK and any client that speaks the Whisper API. |
| `POST` | `/stt/asr` | Native (field `audio_file`), richer response: segments, words, metrics. |
| `POST` | `/stt/emotion` | Speech emotion (GigaAMEmo): angry / sad / neutral / positive. Not part of the OpenAI contract, which has no notion of emotion — hence `/stt/`. |
| `WS` | `/v1/realtime` | **Live dictation — OpenAI Realtime API, transcription mode** (GA dialect). Push audio while speaking, get stabilised words and a final transcript per phrase. Point an OpenAI client (official SDK, LiveKit, Pipecat) at this server's `base_url`. `GET` the same path for the spec. |
| `GET` | `/v1/models`, `/v1/models/{id}` | Models available on this instance (OpenAI format, for GUI clients). |
| `POST` | `/v1/audio/translations` | Not supported (the models transcribe, they do not translate) — returns a proper 400. |
| `GET`  | `/health` | Status, models, queue, feature flags, memory. |
| `GET`  | `/stats` | Live load: process CPU and RAM, GPU utilisation and memory, models with their device, and where inference time goes (per model, VAD, live drafts / finals / emotions) over the last 5 s. Polled by the «Загрузка сервиса» panel in the WebUI, and only while that panel is expanded: nothing is collected in the background (~3 ms per request, ~1 % of a core at 1 Hz). `ENABLE_STATS=false` removes it. |
| `GET`  | `/` | WebUI console: log in with `AUTH_TOKEN`, mic/file input, both API contracts, all formats, word timestamps, emotions ([src/static/index.html](src/static/index.html)). |

A Swagger UI is also available at `http://localhost:9007/docs`.


### `POST /v1/audio/transcriptions` (OpenAI-compatible)

The file field is **`file`** (same as OpenAI). `response_format`: `json` (default),
`text`, `verbose_json`, `srt`, `vtt`.

```bash
# json → {"text": "..."}
curl -s http://localhost:9007/v1/audio/transcriptions \
  -F "file=@audio.wav" \
  -F "response_format=json"

# text → plain text
curl -s http://localhost:9007/v1/audio/transcriptions \
  -F "file=@audio.wav" -F "response_format=text"
```

### `POST /stt/asr` (native)

The file field is **`audio_file`**. Query parameters: `output`
(`json`/`text`/`srt`/`vtt`/`tsv`), `language`, `word_timestamps`, `model`,
`vad` (VAD chunking, defaults to `VAD_CHUNKING`).

```bash
curl -s "http://localhost:9007/stt/asr?output=json&language=ru" \
  -F "audio_file=@audio.wav"
```

The response (`output=json`) contains `text`, `language`, plus `segments` for long
audio, as well as `confidence` / `chars_per_second` (diagnostics).

### SSE streaming (`stream=true`) — response only

> **Read this before designing a client.** What is streamed here is the
> **response**, not the request. The audio still goes up as one complete HTTP
> request; only the text comes back incrementally. To stream the *input* — to
> feed a live microphone into an open connection — use the WebSocket at
> [`/v1/realtime`](#live-dictation--websocket-v1realtime-openai-realtime) instead.

This mirrors OpenAI exactly: their `/v1/audio/transcriptions` with `stream=true`
also streams the response for an already-uploaded file, while streaming *input*
lives in a separate product, the Realtime API over WebSocket. This service
implements both, under the same paths.

How it works: `-F "stream=true"` → `text/event-stream` with
`transcript.text.delta` events (emitted as the server finishes each chunk) and a
final `transcript.text.done` (full text + `usage`). Works with the OpenAI SDK
(`stream=True`). On a long file the first text arrives in ~1 s instead of waiting
for the complete response. Stream chunk size is `STREAM_CHUNK_SEC` (default 12 s);
dropping the connection cancels inference.

```bash
curl -sN http://localhost:9007/v1/audio/transcriptions \
  -H "Authorization: Bearer $AUTH_TOKEN" \
  -F "file=@audio.ogg" -F "stream=true"
```

**Practical consequence:** for a file you already have, text starts appearing
almost immediately. For a live microphone, nothing can be transcribed until the
recording is finished and sent — the model is offline (it needs a complete
segment) and the transport has no way to deliver a partial request body. A client
that wants text *while* the user is still speaking has to cut the audio itself and
send each piece as a separate request, which is an application-level workaround,
not a feature of this API.

### Live dictation — `WebSocket /v1/realtime` (OpenAI Realtime)

Here the **request** streams: you push audio while the person is still speaking
and get text back as they go. The endpoint speaks the **OpenAI Realtime API in
transcription mode** (GA wire protocol, `session.type = "transcription"`; the
older beta event names are accepted too), so an existing client works by changing
its base URL:

```python
from openai import AsyncOpenAI   # pip install "openai[realtime]"

client = AsyncOpenAI(api_key=AUTH_TOKEN, base_url="http://localhost:9007/v1")
async with client.realtime.connect(extra_query={"intent": "transcription"}) as conn:
    await conn.session.update(session={
        "type": "transcription",
        "audio": {"input": {
            "format": {"type": "audio/pcm", "rate": 24000},
            "transcription": {"model": "v4_e2e_rnnt", "language": "ru"},
            "turn_detection": {"type": "server_vad", "silence_duration_ms": 600},
        }},
    })
    await conn.input_audio_buffer.append(audio=base64_pcm16_24k)   # repeat while speaking
    async for event in conn:
        if event.type == "conversation.item.input_audio_transcription.delta":
            print(event.delta, end="")
        elif event.type == "conversation.item.input_audio_transcription.completed":
            print("\nFINAL:", event.transcript)
```

**By default the endpoint behaves exactly as the standard says** — no extra
events, no extra fields. Everything beyond the standard is an opt-in query
parameter (see [Extensions](#extensions-opt-in)).

| | |
|---|---|
| Auth | `Authorization: Bearer <AUTH_TOKEN>`; for browsers the standard subprotocol pair `["realtime", "openai-insecure-api-key.<AUTH_TOKEN>"]`; `?token=` also works. A bad or missing key fails the handshake with **HTTP 403**. Hitting the session limit is different on purpose: the socket opens, you get an `error` event (`rate_limit_exceeded`), then close code **1013** — "not allowed" versus "come back later". |
| Audio | `input_audio_buffer.append` with base64 PCM16 LE mono, **24 kHz** as the standard requires (resampled on the server) or 16 kHz if the session format says `"rate": 16000`. No binary frames, no G.711. |
| Client events | `session.update` (format, `transcription.model` / `language`, `turn_detection` with `threshold` and `silence_duration_ms`, or `null` to cut phrases only on `commit`), `input_audio_buffer.append` / `commit` / `clear`. Anything else (`response.create`, …) gets an `error` event and the socket stays open. |
| Server events | `session.created`, `session.updated`, `input_audio_buffer.speech_started` / `speech_stopped` / `committed` / `cleared`, `conversation.item.added` / `.done`, `conversation.item.input_audio_transcription.delta` / `.completed`, `error`. Every event has an `event_id`. |
| Model names | Any name: a model from `GIGAAM_MODELS` selects it, everything else (`whisper-1`, `gpt-4o-transcribe`, …) maps to the default model. |
| End of session | There is no closing event in this protocol: send `input_audio_buffer.commit` to flush the last phrase, then close the socket. |

**How phrases are cut.** The client decides nothing: silero-vad on the server —
the same neural VAD that chunks uploaded files — finds where a phrase ends
(`silence_duration_ms`, 600 ms by default), trims silence and drops clicks and
coughs. Trimming silence also *improves* accuracy: long stretches of silence make
the model produce filler.

**Speaking without pauses, for as long as you like.** The model takes a bounded
segment, so an open phrase cannot grow forever — but it is not chopped by a
timer either. Once a phrase is longer than `STREAM_SOFT_CUT_SEC` (12 s) it is
closed **at the boundary of the last stabilised word**, preferably where a
micro-pause follows it: everything up to that word becomes a finished item whose
text is taken from the pass that saw context on both sides (so punctuation and
case are right and no second pass is needed), and the rest keeps accumulating as
the next item; if the cut fell mid-sentence, the next item continues in lower
case. Words are never split, and the model window and the cost per tick stay
constant. `STREAM_MAX_PHRASE_SEC` (20 s) remains only as a hard safety cut for
the cases where nothing could be stabilised (drafts off, or pure noise).

**Long sessions.** A session holds audio only for the open phrase, the queue of
phrases waiting for the final pass is bounded, and nothing accumulates per
phrase, so memory does not grow with session length. A session that sends no
client events for `STREAM_IDLE_TIMEOUT_SEC` (120 s) gets an `error` with code
`session_idle_timeout` and is closed, so a hung client cannot hold a slot
forever; silence in the microphone is not idleness — audio keeps flowing.

**What a `delta` is here.** GigaAM is an offline model — it needs a complete
segment — so the authoritative text is per phrase (`completed`). To still show
words while the person is speaking, the server re-decodes the open phrase every
`STREAM_PARTIAL_INTERVAL_MS` (500 ms) and **stabilises** the result: a word is
committed once it appears in two consecutive passes and is at least
`STREAM_PARTIAL_GUARD_MS` (500 ms) away from the end of the audio. A delta in
this protocol appends and cannot be taken back, so only committed words are sent
as deltas. `completed.transcript` is authoritative: if the model revised words it
had already sent — numbers being normalised («двадцать пять» → «25»), a name
fixed by later context — deltas for that phrase stop and the client should
replace the accumulated text with the transcript. Re-decoding costs one model
pass per tick, so with a v3 model it is on only when the model runs on a GPU
(`STREAM_PARTIALS=auto`); on a CPU a phrase arrives as a single delta with the
whole text, like `whisper-1`. Measured on a GTX 1050 Ti: the first words ~1 s
after speech starts, ~70 ms of inference per tick.

**Streaming drafts with GigaAM-v4.** A v4 model can recognise speech as a
stream: it keeps state between chunks and processes each piece of audio once, so
drafts no longer re-decode the open phrase and their cost does not grow with its
length. With a v4 model selected, drafts are therefore on by default **on a CPU
too**. The draft only ever appends — every word but the last one (which may
still be growing) is sent as a delta, and there are no rewrites. The streaming
hypothesis is less accurate than a full-context pass (see
[`docs/V4_EVALUATION.md`](docs/V4_EVALUATION.md)), so the final text of a phrase
still comes from a separate full-context pass and stays authoritative in
`completed`. The encoder step is `STREAM_CONTEXT_MS` = `160`, `320` or `640`
(default: 640 on a CPU, 320 on a GPU): a shorter step shows words sooner, but
drafts get less accurate and cost more — a step has a large fixed cost. Measured
on the reference CPU, one live session with v4 drafts takes about 0.7 of a core
at 640 ms and 1.0 at 160 ms (0.35 without drafts); re-decoding drafts with a v3
model took 1.8 cores.
`STREAM_NATIVE=false` switches v4 back to re-decoding.

#### Extensions (opt-in)

Query parameters on the WebSocket URL; a standard client never sends them and
never sees the extra events.

| Parameter | Effect |
|---|---|
| `tentative=true` | Adds `x.transcription.tentative` `{item_id, committed, tentative, rewrite, changed_from}` on every draft tick: the committed text of the open phrase, its **unstable tail** (the part that may still change — render it as provisional), and whether committed words were just rewritten and from which word. |
| `emotions=true` | Adds `phrase.emotion` `{item_id, dominant, emotions}` after each phrase's `completed`. The emotion model loads on first use and runs on the CPU by default (`EMO_DEVICE=cpu\|cuda\|auto`): ~1 GB does not fit next to two ASR models on a 4 GB card. |
| `partials=true\|false` | Force word-by-word deltas on or off for this session, overriding `STREAM_PARTIALS`. |
| `context_ms=160\|320\|640` | Step of the streaming encoder for this session (GigaAM-v4 models only), overriding `STREAM_CONTEXT_MS`. |

Not implemented: model responses (`response.*`), audio output, ephemeral client
secrets.

Measured cost on the reference CPU: an open session is **~0.5% of a core** for
continuous voice detection plus ~2 MB of buffers; one continuously speaking user
costs about **5% of a core** without drafts. That is why the session limit
(`STREAM_MAX_SESSIONS`, default 32) is much higher than the limit on concurrent
file transcriptions (`MAX_PENDING_REQUESTS`, default 8).

The full protocol is also available machine-readably at **`GET /v1/realtime`**
and in Swagger under the *Streaming* tag (OpenAPI cannot describe a WebSocket).

### Microphone in the WebUI

The console is organised as three tabs, one per task, because these are three
different endpoints rather than variations of one:

| Tab | Endpoint | Options it has |
|---|---|---|
| Живая диктовка *(default)* | `WS /v1/realtime` | words while speaking (`partials`), and the two extensions: unstable tail (`tentative`) and emotions per phrase; VAD is always on |
| Распознавание целиком | `POST /v1/audio/transcriptions` or `POST /stt/asr` | contract, response format, word timestamps, VAD chunking, `stream=true` (OpenAI only) |
| Распознавание эмоций | `POST /stt/emotion` | none — no text is produced |

The model selector lives inside the tabs where it applies — the emotions tab does
not have it, since emotions come from a separate model that never receives it. It
is one block moved between tabs rather than duplicated, so switching tabs does not
reset the selection.

There is deliberately **no language selector**. `language` is an *optional*
parameter in the OpenAI contract, and the endpoints keep accepting it — that is
what compatibility requires — but it cannot change recognition here: the models
take no language hint (v3 is Russian-only, v4 recognises Russian and English by
itself), and `ru` versus `en` returns byte-identical text (verified). It only
labels the `language` field in the response. Offering a control that cannot change
the result would have been a false affordance, so the console leaves it to
`DEFAULT_LANGUAGE` and clients that care set it themselves.

This layout exists because the previous one lied. `stream=true` is a **parameter**
of the OpenAI endpoint that changes how the response comes back, while the live
WebSocket is a **different endpoint** that changes how audio goes in — and one
checkbox used to mean both, depending on whether the input was a file or the
microphone. Emotions had the mirror problem: presented as an option of the
transcription contract when it is its own endpoint with its own model.

VAD chunking is a toggle only on the first tab. In live dictation it cannot be
turned off — the segmenter has no way to find phrase boundaries without it — so it
is stated as a fact rather than offered as a choice.

Audio goes in through one block below the tabs: drop a file, click the frame to
pick one, or press **🎙 Начать запись**. On the live tab the file half is disabled,
since a WebSocket session takes a microphone rather than a file. With the
«нестабильный хвост» extension the tail that may still change is grey, words the
server rewrote are highlighted briefly, and the raw JSON events can be expanded
under the result.

### Supported audio input formats

Practically every common format is accepted: **wav, flac, mp3, ogg/vorbis, opus,
m4a/aac, webm, wma** and others. Decoding is two-stage: `libsndfile` first
(wav/flac/ogg/opus/mp3 — the fast path), everything else falls back to the static
`ffmpeg` binary shipped in the image; resampling uses `scipy` (polyphase). Raw
headerless PCM bytes are not accepted — a container is required (WAV at minimum).
The input file's sample rate and channel count do not matter: everything is
converted to 16 kHz mono automatically.

The effect of format on speed is **negligible**. Measured on the same 137 s clip
(i7-8750H, `v3_e2e_ctc`, best of several runs):

| Format | Size | Decode only | Full request (localhost) |
|---|---|---|---|
| m4a | 1.2 MB | 89 ms | 6.5 s |
| wma | 2.5 MB | 113 ms | 6.9 s |
| wav | 12.9 MB | 157 ms | 6.4 s |
| mp3 | 1.0 MB | 213 ms | 6.7 s |
| flac | 5.5 MB | 224 ms | 6.3 s |
| ogg | 0.8 MB | 241 ms | 6.4 s |
| webm | 1.1 MB | 266 ms | 6.8 s |
| opus | 1.1 MB | 631 ms | 6.9 s |

Decoding takes 0.09–0.6 s against ~6 s of inference (< 10% of the request); the
spread in total time across formats is comparable to the noise between runs.
Practical takeaway: **choose the format by transfer size, not by decode speed** —
over the network, compressed opus/mp3 (~1 MB) beats wav (~13 MB); locally it makes
no difference.

---

## Configuration (environment variables)

Everything is configured through environment variables at runtime — in the
`environment` block of `docker-compose.yml` (comments included there) or via
`docker run -e`. 

Stand marker: `APP_ENV=prod|dev|test|uat` (default `prod`). It only affects the
application icon: on non-production stands the favicon gets a solid frame —
red for dev, blue for test, green for uat — so a tab can never be mistaken for
production. All variants are generated from one source
(`src/static/icons/favicon.svg`) at image build time by `scripts/gen_icons.py`;
the image is the same for every stand. `/health` reports it as `app_env`.

Inference device: `DEVICE=auto|cuda|cpu` (the CPU image has no CUDA provider,
so `auto` means CPU there; the CUDA image defaults to `cuda`), and
`CUDA_MEM_LIMIT_MB` for the GPU memory cap — see [GPU variants](#gpu-variants-cuda-12-and-cuda-13).

### Models: the instance set and per-request selection

An instance serves the set of models listed in `GIGAAM_MODELS` (for example,
`v3_e2e_ctc,v3_e2e_rnnt`): all of them are loaded at startup (weights are fetched
into the volume as needed) and kept warm in RAM — **~1.4 GB each**.

The model set and the default are visible in `/health` (`models`, `default_model`).
With `MODEL_WORKERS > 1` the pool serves the default model only.

#### Model variants

| Value | Punctuation | Notes |
|---|---|---|
| `v4_e2e_rnnt` | yes | **Default (CPU image).** GigaAM-v4, Russian + English. Most accurate variant in the service. |
| `v4_e2e_ctc` | yes | GigaAM-v4, CTC head. Same speed class; can garble digits on fast, unclear speech. |
| `v4_rnnt`, `v4_ctc` | no | GigaAM-v4, raw lowercase text. |
| `v3_e2e_ctc` | yes | **Default in the GPU images.** End-to-end, text normalization, fastest of v3. |
| `v3_e2e_rnnt` | yes | End-to-end, best quality of v3, slower. |
| `v3_ctc` | no | No punctuation, fast — a fallback for interactive dictation. |
| `v3_rnnt` | no | No punctuation, RNNT. |

**GigaAM-v4** (released by SberDevices in November 2026) is the default of the CPU
image. The GPU images keep `v3_e2e_ctc` until v4 is verified on a GPU; to get the
previous behaviour on CPU, set `GIGAAM_MODELS=v3_e2e_ctc`. What is different about v4:

- **Two heads, one set of weights.** A v4 model produces both texts at once, so
  `v4_e2e_rnnt` and `v4_rnnt` (or the CTC pair) are the same loaded model:
  listing both names costs no extra memory.
- **Russian and English.** English words inside Russian speech come out in Latin
  script («YouTube», «Full HD»).
- **Native streaming** for live dictation — see
  [Live dictation](#live-dictation--websocket-v1realtime-openai-realtime).
- On our measurements it makes 26–33 % fewer errors than the v3 e2e variants on
  Russian at the same speed; numbers and caveats are in
  [`docs/V4_EVALUATION.md`](docs/V4_EVALUATION.md).

> v4 has been verified on **CPU only**. It has not been run on a GPU yet.

Changing the set **without rebuilding the image**: edit `GIGAAM_MODELS` in
`docker-compose.yml`, then run `docker compose up -d --force-recreate`.

---

## Model persistence

Weights are **not baked into the image** and **not re-downloaded on every start**.
They live in the named Docker volume `gigaam-models`, mounted at `/app/data`
(`MODEL_CACHE_DIR`). They are downloaded once, on first use of a model, and survive
restarts and image rebuilds.

- Inside the container: `/app/data/onnx/<model>.onnx` (+ `.yaml`); tokenizers for
  the e2e models are at `/app/data/gigaam/<model>_tokenizer.model`.
- Weights source: HF Hub [vvpreo/gigaam-v3-onnx](https://huggingface.co/vvpreo/gigaam-v3-onnx)
  (override with `GIGAAM_ONNX_BASE_URL`); tokenizers come from the SberDevices CDN.
  All over plain HTTPS, no tokens involved.
- Size: an fp32 model is ≈ 845 MB (int8 variants ≈ 215 MB — `GIGAAM_ONNX_VARIANT=.int8`).
- GigaAM-v4 files (`v4_ctc_dynamic*`, `v4_rnnt_dynamic*`, ≈ 915 MB per family,
  int8 ≈ 240 MB) are fetched only when a v4 name is in `GIGAAM_MODELS`, from
  [`vvpreo/gigaam-v4-onnx`](https://huggingface.co/vvpreo/gigaam-v4-onnx) on the
  Hugging Face Hub (override with `GIGAAM_V4_ONNX_BASE_URL`). They are produced by
  `scripts/convert_onnx.py --variants v4_ctc,v4_rnnt` (see its header).

Inspect the volume contents:

```bash
docker run --rm -v gigaam-models:/data alpine ls -lh /data/gigaam
```

> The container runs as an unprivileged user (uid 1000). If the weights volume was
> created by an older (root) version of the image, run this once:
> `docker run --rm -v gigaam-models:/data alpine chown -R 1000:1000 /data`.

---

## Performance (on this CPU)

Host: **Intel Core i7-8750H** (6 cores / 12 threads, 2.2 GHz), 64 GB RAM, no GPU.

GPU numbers (DGX Spark, GB10) are in [`docs/SPARK_BENCHMARK.md`](docs/SPARK_BENCHMARK.md).

<!-- PERF_TABLE_START -->
Measured on 30 clips from FLEURS `ru_ru` (6.2 min of clean read speech). Details,
error analysis and caveats are in [`docs/RU_QUALITY.md`](docs/RU_QUALITY.md).

| Model | WER | CER | RTF | Speed | RAM (loaded) |
|---|---|---|---|---|---|
| `v3_e2e_rnnt` | **4.9 %** | 1.3 % | 0.111 | 9.0× | 1.44 GiB |
| `v3_e2e_ctc` | 6.2 % | 1.3 % | 0.088 | 11.3× | 1.41 GiB |
| `v3_ctc` | 8.3 % | 2.2 % | 0.091 | 10.9× | 1.42 GiB |

**Recommendation:** this table covers the v3 models only. The default
`v4_e2e_rnnt` is more accurate than any of them at the same speed — see
[`docs/V4_EVALUATION.md`](docs/V4_EVALUATION.md). Among v3, `v3_e2e_rnnt` gives
the best Russian quality and `v3_e2e_ctc` is slightly faster.
<!-- PERF_TABLE_END -->

**RTF** (realtime factor) = processing time / audio duration; lower is better
(`0.1` ≈ 10× faster than realtime). For short dictation clips (2–15 s), latency is
RTF·duration plus network overhead.

### Scaling across cores (single worker)

Inference speed scales **non-linearly** with cores — returns diminish quickly
(small ops do not parallelize, and the cores contend for the shared memory bus).
Measurement: the same i7-8750H, `v3_e2e_ctc`, a 20 s clip,
`torch.set_num_threads(N)`, best of 3 runs:

| CPU threads | Time | Speedup | Speed | Per-core efficiency |
|---|---|---|---|---|
| 1 | 2.37 s | ×1.0 | 8.5× | 8.5× |
| 2 | 1.37 s | ×1.73 | 14.6× | 7.3× |
| 3 | 1.05 s | ×2.26 | 19.0× | 6.3× |
| 4 | 0.90 s | ×2.63 | 22.3× | 5.6× |
| 6 | 0.83 s | ×2.86 | 24.2× | 4.0× |

Practical conclusions for tuning `MODEL_WORKERS` × `OMP_NUM_THREADS`:

- **Minimum latency for a single request** (interactive dictation, one user):
  1 worker with all cores — the current default. Note that 3–4 cores already give
  almost the same result as 6.
- **Maximum aggregate throughput** (several concurrent clients): several workers
  with 2–3 cores each is a better deal — for example, 3 workers × 2 threads add up
  to ~44× realtime versus 24× for "1 worker × 6 threads" on the same cores. The
  price: ~1.4 GB of extra RAM per additional worker (its own copy of the model) and
  a slower individual request; the real total is slightly below the theoretical one
  because of the shared memory bus.

On different hardware the absolute numbers will differ, but the shape of the curve
(diminishing returns past 2–4 cores) is typical for CPU inference with torch.

---

## Integration

### Desktop dictation clients

Any dictation app that lets you point it at a custom OpenAI-compatible endpoint
works without adaptation. Typical settings:

- **API Endpoint:** `http://<service-address>:9007/v1/audio/transcriptions`
- **API Key:** the `AUTH_TOKEN` value the service was started with (leave empty if
  authorization is disabled)
- **Model Name:** `whisper-1` — or any name from `GIGAAM_MODELS` to pick a
  specific model

Two things to check if it does not connect: the scheme is `http://` unless you put
the service behind a TLS-terminating proxy, and the host must actually be reachable
from the client machine (same LAN — direct IP; a remote host — an SSH port forward
such as `-L 9007:localhost:9007`).

### OpenAI Python SDK

The service is a drop-in replacement for the OpenAI Whisper API:

```python
from openai import OpenAI

client = OpenAI(base_url="http://<service-address>:9007/v1/", api_key="<AUTH_TOKEN>")

with open("audio.wav", "rb") as f:
    r = client.audio.transcriptions.create(
        model="whisper-1",          # ignored
        file=f,
        language="ru",
        response_format="json",     # or "text", "verbose_json"
    )
print(r.text)
```

For plain `curl`, see the [API](#api) section above (both `/v1/...` and `/stt/asr`).

---

## Quality evaluation

- **GigaAM-v4 against v3** — WER on 1000 clips from five open sets (Russian and
  English), streaming quality, speed and memory on a CPU:
  [`docs/V4_EVALUATION.md`](docs/V4_EVALUATION.md). The tooling that produced it
  lives in [`benchmark/quality/`](benchmark/quality/README.md) and runs the same
  engine code as the image.
- **GigaAM-v3 on FLEURS** — the earlier report, WER/CER plus RTF and RAM:
  [`docs/RU_QUALITY.md`](docs/RU_QUALITY.md).

---

## Operations

```bash
docker compose up -d / down / logs -f / ps       # the service
./build.sh                                       # build a local image
./build.sh myuser/up-and-run-stt --push              # build + publish to Docker Hub
curl -s localhost:9007/health | python3 -m json.tool   # status

# quick run against the bundled sample (token — from docker-compose.yml):
curl -s localhost:9007/v1/audio/transcriptions \
  -H "Authorization: Bearer <AUTH_TOKEN>" \
  -F "file=@sample-data/Sobolev_Andrey_1_0_00-2_17.ogg" -F "response_format=text"
```

## Tests

The integration tests talk to a running service (`docker compose up -d`, then wait
for `model_loaded: true`):

```bash
uv sync --group dev
uv run pytest tests/ -v
```

Coverage: /health, authorization, both endpoints, the model registry, every input
format, the size limit (`413`), backpressure (`429`), and event-loop liveness during
transcription. To point them at a different service address, use `STT_BASE_URL` /
`STT_AUTH_TOKEN`.

`tests/test_v4.py` covers the GigaAM-v4 models and streaming drafts; it runs only
against an instance that has a v4 name in `GIGAAM_MODELS` and is skipped
otherwise. `tests/test_v4_core.py` and `tests/test_stabilizer.py` are pure unit
tests that need no service (`test_v4_core.py` needs numpy, so run it from the
project environment: `.venv/bin/python -m pytest tests/test_v4_core.py`).

## Troubleshooting

- **`/health` stays at `model_loaded: false` for a long time** — the first start
  downloads the weights; watch `docker compose logs -f`. The healthcheck
  `start_period` is 300 s.
- **Not reachable from another machine** — check that port `9007` is visible from
  the client (LAN/SSH), that you are using `http://`, and that the firewall is not
  blocking it.
- **Slow on long audio** — that is the CPU; for interactive dictation use short
  clips and, if needed, `v3_ctc` (faster, no punctuation).

## Licenses and credits

- The project is based on the work of **Andrey Sobolev**
  ([haiodo/oaitt](https://github.com/haiodo/oaitt)) — the original author of the
  OAITT server. This fork and `haiodo/oaitt` are MIT (see `LICENSE`; the Andrey
  Sobolev copyright is preserved).
- `gigaam` (vendored under `vendor/gigaam`) — MIT, SberDevices.
- `benchmark/quality/word_substitutions.tsv` — from the GigaAM repository
  (MIT, SberDevices): Russian spellings of English words, used to normalise WER.
