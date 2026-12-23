"""
GigaAM-v4 в работающем сервисе: модели `v4_e2e_ctc`, `v4_ctc`, `v4_e2e_rnnt`,
`v4_rnnt` и потоковые черновики живой диктовки.

Тесты идут только против экземпляра, где v4 включена в GIGAAM_MODELS; на
остальных (в том числе в CI, где сервис поднимается с моделью по умолчанию)
они пропускаются.
"""

import asyncio
import re

import pytest
import requests

from test_realtime_ws import T, _run, pcm24, rt_url  # noqa: F401  (фикстуры и раннер)

TIMEOUT = 300
PAIRS = {"v4_e2e_ctc": "v4_ctc", "v4_e2e_rnnt": "v4_rnnt"}


@pytest.fixture(scope="module")
def v4_models(base_url):
    models = requests.get(f"{base_url}/health", timeout=10).json()["models"]
    enabled = [m for m in models if m.startswith("v4_")]
    if not enabled:
        pytest.skip("GigaAM-v4 is not enabled on this instance")
    return enabled


def _transcribe(base_url, headers, path, model, **data):
    with open(path, "rb") as f:
        r = requests.post(
            f"{base_url}/v1/audio/transcriptions",
            headers=headers,
            files={"file": ("a.wav", f)},
            data={"model": model, **data},
            timeout=TIMEOUT,
        )
    assert r.status_code == 200, (model, r.text)
    return r


def _words(text):
    return re.findall(r"\w+", text.lower().replace("ё", "е"))


def test_every_v4_model_transcribes(base_url, auth_headers, short_wav, v4_models):
    for model in v4_models:
        text = _transcribe(base_url, auth_headers, short_wav, model, response_format="json").json()["text"]
        assert "транскрипци" in text.lower(), (model, text)


def test_e2e_head_punctuates_and_raw_head_does_not(base_url, auth_headers, short_wav, v4_models):
    pairs = [(e2e, raw) for e2e, raw in PAIRS.items() if e2e in v4_models and raw in v4_models]
    if not pairs:
        pytest.skip("no e2e/raw pair of one v4 family is enabled")
    for e2e, raw in pairs:
        rich = _transcribe(base_url, auth_headers, short_wav, e2e, response_format="json").json()["text"]
        plain = _transcribe(base_url, auth_headers, short_wav, raw, response_format="json").json()["text"]
        assert plain == plain.lower() and not re.search(r"[.,!?]", plain), plain
        assert rich != rich.lower() and re.search(r"[.,!?]", rich), rich
        # обе головы слушают один энкодер — слова в основном те же
        a, b = set(_words(rich)), set(_words(plain))
        assert len(a & b) >= 0.6 * len(b), (rich, plain)


def test_word_timestamps(base_url, auth_headers, short_wav, v4_models):
    for model in v4_models:
        data = _transcribe(
            base_url, auth_headers, short_wav, model,
            response_format="verbose_json", **{"timestamp_granularities[]": "word"},
        ).json()
        words = data["words"]
        assert len(words) >= 3, (model, data)
        starts = [w["start"] for w in words]
        assert starts == sorted(starts)
        assert all(0 <= w["start"] <= w["end"] <= 8.5 for w in words), words
        # знак препинания, пришедший после паузы, не растягивает слово
        assert all(w["end"] - w["start"] < 3 for w in words), words
        assert "".join(_words(" ".join(w["word"] for w in words))) == "".join(_words(data["text"]))


def test_long_audio_is_chunked(base_url, auth_headers, sample_path, v4_models):
    data = _transcribe(
        base_url, auth_headers, sample_path, v4_models[0], response_format="verbose_json"
    ).json()
    assert data["duration"] > 120
    assert len(data["segments"]) >= 3
    assert len(_words(data["text"])) > 50


def test_live_drafts_are_streamed_by_the_model(rt_url, token, pcm24, v4_models):
    """
    С моделью v4 черновики включены по умолчанию (и на CPU): слова фразы
    приходят дельтами до её завершения, а completed остаётся авторитетным.
    """
    url = f"{rt_url}&model={v4_models[0]}"
    events = asyncio.run(_run(url, token, pcm24, realtime=True, update={
        "type": "transcription",
        "audio": {"input": {
            "format": {"type": "audio/pcm", "rate": 24000},
            "transcription": {"model": v4_models[0], "language": "ru"},
            "turn_detection": {"type": "server_vad", "silence_duration_ms": 500},
        }},
    }))
    completed = [e for e in events if e["type"] == T + "completed" and e["transcript"]]
    assert completed, [e["type"] for e in events]
    per_item = [
        [e for e in events if e["type"] == T + "delta" and e["item_id"] == c["item_id"]]
        for c in completed
    ]
    assert max(len(d) for d in per_item) > 2, "черновики не шли по словам"
    for c, deltas in zip(completed, per_item):
        ci = events.index(c)
        assert all(events.index(e) < ci for e in deltas)
    assert "транскрипци" in " ".join(c["transcript"] for c in completed).lower()


@pytest.mark.parametrize("context_ms", [160, 640])
def test_stream_step_is_selectable(rt_url, token, pcm24, v4_models, context_ms):
    url = f"{rt_url}&model={v4_models[0]}&context_ms={context_ms}&tentative=true"
    events = asyncio.run(_run(url, token, pcm24[: 24000 * 2 * 8], realtime=True, update={
        "type": "transcription",
        "audio": {"input": {
            "format": {"type": "audio/pcm", "rate": 24000},
            "transcription": {"model": v4_models[0], "language": "ru"},
        }},
    }))
    drafts = [e for e in events if e["type"] == "x.transcription.tentative"]
    assert drafts, [e["type"] for e in events]
    # потоковая гипотеза только дописывается: зафиксированное не переписывается
    assert not any(e["rewrite"] for e in drafts)
    for prev, cur in zip(drafts, drafts[1:]):
        if prev["item_id"] == cur["item_id"]:
            assert cur["committed"].startswith(prev["committed"]), (prev, cur)


def test_partials_can_be_turned_off(rt_url, token, pcm24, v4_models):
    url = f"{rt_url}&model={v4_models[0]}&partials=false"
    events = asyncio.run(_run(url, token, pcm24, realtime=True, update={
        "type": "transcription",
        "audio": {"input": {
            "format": {"type": "audio/pcm", "rate": 24000},
            "transcription": {"model": v4_models[0], "language": "ru"},
        }},
    }))
    for c in [e for e in events if e["type"] == T + "completed" and e["transcript"]]:
        deltas = [e["delta"] for e in events if e["type"] == T + "delta" and e["item_id"] == c["item_id"]]
        assert deltas == [c["transcript"]]
