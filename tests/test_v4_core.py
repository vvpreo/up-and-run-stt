"""
GigaAM-v4: логика ядра без весов и без сервиса (чистые юнит-тесты).

Проверяется то, что легко сломать незаметно, — состояние между кусками
потока. Сессии ONNX подменены детерминированными заглушками, поэтому тесты
быстрые и не требуют ни модели, ни запущенного сервиса:

- декодер, получивший кадры энкодера кусками, выдаёт те же токены и те же
  номера кадров, что и на цельной последовательности (CTC и RNN-T);
- поток, которому звук подают пакетами произвольной длины, отдаёт в энкодер
  ровно те же мел-кадры, что получились бы на цельном файле, и шагами нужного
  размера.

В CI тесты идут в образе без зависимостей сервиса (там нет numpy) — в этом
случае модуль пропускается; локально он запускается из окружения проекта:
`.venv/bin/python -m pytest tests/test_v4_core.py`.
"""

import pytest

np = pytest.importorskip("numpy")

from src.asr.features import NumpyFeatureExtractor
from src.asr.v4_core import DecodeState, V4Core, V4Stream, V4_MODELS

BLANK = 4


class _FakeCtcHead:
    """«Голова»: первая строка кадра (целое) и есть метка."""

    def run(self, _, feeds):
        enc = feeds["encoded"][0]                    # (D, T)
        labels = enc[0].astype(int)
        log_probs = np.full((1, enc.shape[1], BLANK + 1), -10.0, dtype=np.float32)
        log_probs[0, np.arange(enc.shape[1]), labels] = 0.0
        return (log_probs,)


class _FakePredictor:
    """Состояние предсказателя = число выданных токенов (растёт на 1 за вызов)."""

    def run(self, _, feeds):
        h = feeds["hi"] + 1
        dec = np.zeros((1, 1, 2), dtype=np.float32)
        dec[0, 0, 0] = h[0, 0, 0]
        return dec, h, feeds["ci"]


class _FakeJoint:
    """
    Кадр хранит, сколько токенов на нём надо выдать (строка 0) и какой токен
    (строка 1). Токен выдаётся, пока счётчик предсказателя, сброшенный на
    границе кадра, меньше нужного числа, — так на одном кадре может выйти
    несколько токенов подряд, как у настоящего RNN-T.
    """

    def __init__(self, emitted_before):
        self.emitted_before = emitted_before        # кадр -> токенов выдано до него

    def run(self, _, feeds):
        enc, dec = feeds["enc"][0], feeds["dec"]     # (D, n), (1, H, 1)
        done = int(dec[0, 0, 0]) - 1                 # всего выдано токенов к этому моменту
        out = np.full((1, enc.shape[1], 1, BLANK + 1), -10.0, dtype=np.float32)
        for j in range(enc.shape[1]):
            frame_id = int(enc[2, j])
            want, token = int(enc[0, j]), int(enc[1, j])
            emitted_here = done - self.emitted_before[frame_id]
            out[0, j, 0, token if emitted_here < want else BLANK] = 0.0
        return (out,)


def _core(family: str) -> V4Core:
    core = V4Core(family)
    core.blank = {"e2e": BLANK, "raw": BLANK}
    core._pred_layers, core._pred_hidden, core._max_symbols = 1, 1, 10
    return core


def _split(encoded, cuts):
    edges = [0, *cuts, encoded.shape[1]]
    return [encoded[:, a:b] for a, b in zip(edges, edges[1:])]


@pytest.mark.parametrize("cuts", [[], [1], [3, 4], [2, 5, 9], list(range(1, 12))])
def test_ctc_decoding_survives_chunk_boundaries(cuts):
    core = _core("v4_ctc")
    core._heads = {"e2e": [_FakeCtcHead()]}
    # повторы, blank между одинаковыми метками, граница посреди повтора
    labels = [BLANK, 1, 1, BLANK, 1, 2, 2, 2, BLANK, BLANK, 3, 3]
    encoded = np.array([labels], dtype=np.float32)

    whole = DecodeState()
    core.decode("e2e", encoded, whole)
    assert whole.tokens == [1, 1, 2, 3]
    assert whole.frames == [1, 4, 5, 10]

    chunked = DecodeState()
    for part in _split(encoded, cuts):
        core.decode("e2e", part, chunked)
    assert (chunked.tokens, chunked.frames) == (whole.tokens, whole.frames)
    assert chunked.frame_offset == len(labels)


@pytest.mark.parametrize("cuts", [[], [1], [2, 3], [4, 9], list(range(1, 14))])
def test_rnnt_decoding_survives_chunk_boundaries(cuts):
    # (сколько токенов выдать на кадре, какой токен)
    plan = [(0, 0), (1, 1), (0, 0), (2, 2), (0, 0), (0, 0), (0, 0), (0, 0),
            (0, 0), (0, 0), (1, 3), (3, 1), (0, 0), (1, 2)]
    before, total = [], 0
    for want, _ in plan:
        before.append(total)
        total += want
    encoded = np.array(
        [[w for w, _ in plan], [t for _, t in plan], list(range(len(plan)))], dtype=np.float32
    )
    expected_tokens = [t for w, t in plan for _ in range(w)]
    expected_frames = [i for i, (w, _) in enumerate(plan) for _ in range(w)]

    core = _core("v4_rnnt")
    core._heads = {"e2e": [_FakePredictor(), _FakeJoint(before)]}

    whole = DecodeState()
    core.decode("e2e", encoded, whole)
    assert (whole.tokens, whole.frames) == (expected_tokens, expected_frames)

    chunked = DecodeState()
    for part in _split(encoded, cuts):
        core.decode("e2e", part, chunked)
    assert (chunked.tokens, chunked.frames) == (expected_tokens, expected_frames)


def test_rnnt_gives_up_on_a_frame_after_max_symbols():
    core = _core("v4_rnnt")
    core._max_symbols = 3
    # кадр 1 «хочет» выдавать токены бесконечно
    encoded = np.array([[0, 99, 0], [0, 1, 0], [0, 1, 2]], dtype=np.float32)
    core._heads = {"e2e": [_FakePredictor(), _FakeJoint([0, 0, 0])]}
    state = DecodeState()
    core.decode("e2e", encoded, state)
    assert state.tokens == [1, 1, 1] and state.frames == [1, 1, 1]


@pytest.mark.parametrize("packet", [160, 1600, 3333, 16000])
def test_stream_feeds_the_encoder_the_same_mel_frames(packet):
    """Мел-кадры потока, склеенные по шагам, совпадают с кадрами цельного файла."""
    core = _core("v4_ctc")
    core.featurizer = NumpyFeatureExtractor(
        sample_rate=16000, features=64, win_length=320, hop_length=160, n_fft=320, center=False
    )
    core.n_mels, core.subsampling, core.frame_shift_ms, core.encoder_dim = 64, 4, 40.0, 8
    core.contexts = {160: 32, 320: 32, 640: 32}
    seen = []

    def fake_encoder(mel, context_frames, front, caches, position, valid, pad_to=None):
        seen.append((mel.copy(), context_frames, pad_to))
        return np.zeros((8, mel.shape[1] // 4), dtype=np.float32), front, caches, position, valid

    core.run_encoder = fake_encoder
    rng = np.random.default_rng(7)
    audio = rng.standard_normal(16000 * 3 + 777).astype(np.float32) * 0.1

    stream = V4Stream(core, 320)
    for i in range(0, len(audio), packet):
        stream.feed(audio[i:i + packet], final=i + packet >= len(audio))

    assert stream.finished and stream.samples == len(audio)
    step = 320 // 40 * 4                              # мел-кадров на шаг
    assert all(ctx == 8 and pad == step for _, ctx, pad in seen)
    # все вызовы, кроме последнего, — целое число шагов
    assert all(mel.shape[1] % step == 0 for mel, _, _ in seen[:-1])
    got = np.concatenate([mel for mel, _, _ in seen], axis=1)
    np.testing.assert_allclose(got, core.featurizer(audio), rtol=0, atol=1e-5)

    # после закрытия поток новых кадров не выдаёт
    assert stream.feed(audio[:1600]).shape == (8, 0)


def test_unsupported_context_is_rejected():
    core = _core("v4_ctc")
    core.contexts = {160: 32, 320: 32, 640: 32}
    core.frame_shift_ms, core.subsampling, core.n_mels = 40.0, 4, 64
    with pytest.raises(ValueError):
        V4Stream(core, 200)


def test_model_names_map_to_shared_families():
    assert V4_MODELS["v4_e2e_ctc"] == ("v4_ctc", "e2e")
    assert V4_MODELS["v4_ctc"] == ("v4_ctc", "raw")
    assert V4_MODELS["v4_e2e_rnnt"][0] == V4_MODELS["v4_rnnt"][0] == "v4_rnnt"
    from src.config import weight_family

    assert weight_family("v4_e2e_ctc") == weight_family("v4_ctc") == "v4_ctc"
    assert weight_family("v3_e2e_ctc") != weight_family("v3_ctc")
