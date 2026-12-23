"""
Движок GigaAM-v4 (ONNX Runtime) — модели `v4_e2e_ctc`, `v4_ctc`,
`v4_e2e_rnnt`, `v4_rnnt`.

Экземпляр движка — это «вид» на общее ядро семейства (src/asr/v4_core.py):
имя модели выбирает голову (e2e — текст с пунктуацией, raw — сырой), а веса
энкодера у `v4_e2e_ctc` и `v4_ctc` (и у пары rnnt) одни на двоих.

Вся обвязка — нарезка длинного аудио, VAD, сегменты, SSE-стриминг ответа —
унаследована от движка v3: отличается только то, как один кусок аудио
превращается в токены, и появляется потоковый режим (`open_stream`), которого
у v3 нет.
"""

import logging
from typing import List, Optional, Tuple

import numpy as np

from src.asr.onnx_engine import GigaAMOnnxASR, _group_words
from src.asr.v4_core import V4_MODELS, DecodeState, V4Core, get_core
from src.config import SAMPLE_RATE
from src.models.schemas import WordTimestamp

logger = logging.getLogger(__name__)


class V4LiveStream:
    """
    Потоковое распознавание одной фразы: звук подаётся по мере поступления,
    гипотеза только дописывается (уже выданные токены не меняются). Каждый
    кусок звука проходит через энкодер один раз, поэтому цена не зависит от
    длины фразы — в отличие от перераспознавания всей фразы на каждый тик.
    """

    def __init__(self, engine: "GigaAMV4OnnxASR", context_ms: int) -> None:
        self._engine = engine
        self._core = engine.core
        self._head = engine.head
        self._stream = self._core.open_stream(context_ms)
        self._state = DecodeState()
        self.context_ms = context_ms

    @property
    def samples(self) -> int:
        """Сколько отсчётов уже подано в поток."""
        return self._stream.samples

    def feed(self, audio: np.ndarray, final: bool = False) -> None:
        """Подать очередной кусок (float32, 16 кГц); `final` досчитывает хвост."""
        from src.services.meter import meter

        with self._core.lock:
            with meter.timed(f"asr:{self._engine.model_name}:stream", len(audio) / SAMPLE_RATE):
                encoded = self._stream.feed(audio, final=final)
                self._core.decode(self._head, encoded, self._state)

    @property
    def text(self) -> str:
        return self._core.tokenizers[self._head].decode(self._state.tokens)

    def words(self) -> List[WordTimestamp]:
        """Слова гипотезы с таймстемпами от начала потока."""
        return _group_words(
            self._core.tokenizers[self._head],
            self._state.tokens,
            self._state.frames,
            self._core.frame_shift_ms / 1000,
            0.0,
        )


class GigaAMV4OnnxASR(GigaAMOnnxASR):
    """ASR-движок GigaAM-v4: одна голова общего ядра семейства."""

    SUPPORTED = set(V4_MODELS)

    def __init__(self, model_name: Optional[str] = None) -> None:
        super().__init__(model_name)
        family, self.head = V4_MODELS[self.model_name]
        self.core: V4Core = get_core(family)
        # Головы семейства делят сессии энкодера — и замок у них общий.
        self.model_lock = self.core.lock

    # ------------------------------------------------------------------ load

    def load_model(self) -> None:
        self.core.load()
        self.model = self.core
        self.tokenizer = self.core.tokenizers[self.head]
        self.featurizer = self.core.featurizer
        self.device = self.core.device
        if self.device == "cuda":
            # Прогрев: первый прогон на GPU платит за загрузку ядер и подбор
            # алгоритмов cuDNN — пусть эту задержку получит не пользователь.
            try:
                import time

                t0 = time.perf_counter()
                for sec in (2, 6):
                    self._infer_chunk(np.zeros(sec * SAMPLE_RATE, dtype=np.float32))
                logger.info(f"GPU warm-up for '{self.model_name}' took {time.perf_counter() - t0:.2f} s")
            except Exception:
                logger.exception("GPU warm-up failed (non-fatal)")

    def is_loaded(self) -> bool:
        # Ядро могла выгрузить вторая голова семейства (таймаут простоя).
        return self.model is not None and self.core.loaded

    def _cleanup_model(self) -> None:
        self.core.unload()
        self.tokenizer = None

    def get_info(self) -> dict:
        info = super().get_info()
        info["family"] = self.core.family
        info["head"] = self.head
        info["streaming_contexts_ms"] = sorted(getattr(self.core, "contexts", {}))
        return info

    # ------------------------------------------------------------- inference

    def _infer_chunk(self, audio: np.ndarray) -> Tuple[str, List[int], List[int], float]:
        from src.services.meter import meter

        core = self.core
        state = DecodeState()
        with meter.timed(f"asr:{self.model_name}", len(audio) / SAMPLE_RATE):
            feats = core.featurizer(audio)
            if feats.shape[1]:
                core.decode(self.head, core.encode(feats), state)
        return (
            self.tokenizer.decode(state.tokens),
            state.tokens,
            state.frames,
            core.frame_shift_ms / 1000,
        )

    # ------------------------------------------------------------- streaming

    def open_stream(self, context_ms: int) -> V4LiveStream:
        """Новый поток черновиков (см. V4LiveStream)."""
        self.update_activity()
        self.ensure_model_loaded()
        return V4LiveStream(self, context_ms)
