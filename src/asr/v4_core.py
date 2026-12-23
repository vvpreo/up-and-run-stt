"""
Ядро GigaAM-v4 на ONNX Runtime — без PyTorch.

v4 устроена иначе, чем v3, поэтому у неё своё ядро:

- Энкодер Zapformer экспортируется как «потоковый» набор графов: frontend
  (свёрточный вход, причинный) + step (слои внимания с кэшами). Один и тот же
  step-граф работает в двух режимах — весь файл разом (`context_frames=-1`,
  полный контекст) и по кускам в 160/320/640 мс с сохранением состояния между
  вызовами. Поэтому одна копия весов в памяти обслуживает и обычные запросы,
  и живую диктовку.
- У модели две «головы» на одном энкодере: `e2e` (текст с пунктуацией,
  регистром и цифрами) и `raw` (сырой текст строчными). Отдельных e2e-весов,
  как у v3, нет: `v4_e2e_ctc` и `v4_ctc` — это одна загруженная модель.

Семейства: `v4_ctc` (головы — CTC, посимвольный словарь) и `v4_rnnt`
(головы — RNN-T, sentencepiece). Раскладка файлов — как у апстримного
`GigaAMStreaming.to_onnx(dynamic_context=True)`, см. scripts/convert_onnx.py.

Декодирование — порт апстримных `CTCGreedyDecoding` / `RNNTGreedyDecoding`
на numpy; состояние декодера (`DecodeState`) переживает границы кусков, так
что потоковый и офлайновый пути используют один и тот же код.
"""

import json
import logging
import os
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from src.asr.features import NumpyFeatureExtractor

logger = logging.getLogger(__name__)

# Откуда скачивать ONNX-файлы v4 (без завершающего /).
V4_ONNX_BASE_URL = os.getenv(
    "GIGAAM_V4_ONNX_BASE_URL",
    "https://huggingface.co/vvpreo/gigaam-v4-onnx/resolve/main",
)

HEADS = ("e2e", "raw")
# Имя модели в API -> (семейство, голова)
V4_MODELS: Dict[str, Tuple[str, str]] = {
    "v4_e2e_ctc": ("v4_ctc", "e2e"),
    "v4_ctc": ("v4_ctc", "raw"),
    "v4_e2e_rnnt": ("v4_rnnt", "e2e"),
    "v4_rnnt": ("v4_rnnt", "raw"),
}

# Сколько кадров энкодера joint оценивает за один вызов. Пустые кадры не
# меняют состояние предсказателя, поэтому окно проходит их пачкой.
_JOINT_WINDOW = 8


@dataclass
class DecodeState:
    """Состояние greedy-декодера между кусками одного потока."""

    previous: Optional[int] = None          # последняя метка (CTC) / токен (RNN-T)
    hidden: Optional[Tuple[np.ndarray, np.ndarray]] = None   # LSTM-состояние предсказателя
    prediction: Optional[np.ndarray] = None                  # выход предсказателя, ещё не израсходованный
    prediction_hidden: Optional[Tuple[np.ndarray, np.ndarray]] = None
    repeats: int = 0                        # подряд выданных токенов на текущем кадре
    frame_offset: int = 0                   # сколько кадров энкодера уже разобрано
    tokens: List[int] = field(default_factory=list)
    frames: List[int] = field(default_factory=list)


class _Tokenizer:
    """sentencepiece (RNN-T) или посимвольный словарь (CTC)."""

    def __init__(self, model_path: Optional[str], vocab: Optional[List[str]]):
        if model_path:
            from sentencepiece import SentencePieceProcessor

            self.sp = SentencePieceProcessor()
            self.sp.load(model_path)
            self.vocab = None
        else:
            self.sp = None
            self.vocab = list(vocab or [])

    def __len__(self) -> int:
        return self.sp.get_piece_size() if self.sp else len(self.vocab)

    def decode(self, ids: List[int]) -> str:
        if self.sp:
            return self.sp.decode(ids)
        return "".join(self.vocab[i] for i in ids)

    def id_to_str(self, token_id: int) -> str:
        if self.sp:
            return self.sp.id_to_piece(token_id)
        return self.vocab[token_id]


class V4Stream:
    """
    Один поток распознавания: аудио на вход кусками любой длины, на выход —
    новые кадры энкодера. Хранит недообработанный хвост звука и мел-кадров,
    состояния frontend и кэши слоёв. Создаётся через `V4Core.open_stream`.
    """

    def __init__(self, core: "V4Core", context_ms: int) -> None:
        contexts = core.contexts
        if context_ms not in contexts:
            raise ValueError(
                f"Unsupported future context {context_ms} ms; choose from {sorted(contexts)}"
            )
        self.core = core
        self.context_ms = context_ms
        self.chunk = int(context_ms / core.frame_shift_ms)       # кадров энкодера на шаг
        self.mel_per_step = self.chunk * core.subsampling        # мел-кадров на шаг
        self._wave = np.zeros(0, dtype=np.float32)
        self._mel = np.zeros((core.n_mels, 0), dtype=np.float32)
        self._front = core.zero_front()
        self._caches = core.zero_caches()
        self._position = 0
        self._valid = 0
        self.samples = 0
        self.finished = False

    def feed(self, audio: np.ndarray, final: bool = False) -> np.ndarray:
        """
        Принимает очередной кусок звука; возвращает новые кадры энкодера
        формы (D, n) — n может быть 0, пока не набрался полный шаг. `final`
        досчитывает хвост (последний неполный шаг) и закрывает поток.
        """
        core = self.core
        if self.finished:
            return np.zeros((core.encoder_dim, 0), dtype=np.float32)
        if len(audio):
            self.samples += len(audio)
            self._wave = np.concatenate((self._wave, np.asarray(audio, dtype=np.float32)))

        # Мел-кадры считаем только по полным окнам; остаток звука (перекрытие
        # окна) остаётся до следующего куска — так кадры совпадают с теми,
        # что получились бы на цельном файле.
        n_fft, hop = core.featurizer.n_fft, core.featurizer.hop_length
        frames = max(0, (len(self._wave) - n_fft) // hop + 1)
        if frames:
            count = (frames - 1) * hop + n_fft
            self._mel = np.concatenate((self._mel, core.featurizer(self._wave[:count])), axis=1)
            self._wave = self._wave[frames * hop:]

        total = self._mel.shape[1]
        step = self.mel_per_step
        ready = total if final else total // step * step
        self.finished = final
        if not ready:
            return np.zeros((core.encoder_dim, 0), dtype=np.float32)
        mel, self._mel = self._mel[:, :ready], self._mel[:, ready:]
        encoded, self._front, self._caches, self._position, self._valid = core.run_encoder(
            mel, self.chunk, self._front, self._caches, self._position, self._valid, pad_to=step
        )
        return encoded


class V4Core:
    """Сессии ONNX одного семейства v4 (общие для голов e2e и raw)."""

    def __init__(self, family: str) -> None:
        if family not in ("v4_ctc", "v4_rnnt"):
            raise ValueError(f"Unknown GigaAM-v4 family: {family}")
        self.family = family
        self.prefix = f"{family}_dynamic"
        self.is_rnnt = family.endswith("rnnt")
        # Один замок на семейство: обе головы делят сессии энкодера.
        self.lock = threading.RLock()
        self.loaded = False
        self.device = "cpu"
        self.featurizer: Optional[NumpyFeatureExtractor] = None
        self.tokenizers: Dict[str, _Tokenizer] = {}
        self.blank: Dict[str, int] = {}
        self._frontend = None
        self._step = None
        self._heads: Dict[str, list] = {}
        self._front_spec: list = []
        self._cache_spec: list = []
        self._step_inputs: List[str] = []
        self._front_inputs: List[str] = []

    # ------------------------------------------------------------------ load

    def files(self, variant: str = "") -> List[str]:
        """Имена файлов семейства (variant — суффикс весов энкодера, напр. '.int8')."""
        p = self.prefix
        names = [
            f"{p}.yaml",
            f"{p}.streaming.json",
            f"{p}_stream_frontend.onnx",
            f"{p}_stream_step{variant}.onnx",
        ]
        for head in HEADS:
            if self.is_rnnt:
                names += [
                    f"{p}_{head}_decoder.onnx",
                    f"{p}_{head}_joint.onnx",
                    f"{p}_{head}_tokenizer.model",
                ]
            else:
                names.append(f"{p}_{head}_ctc.onnx")
        return names

    def load(self) -> None:
        with self.lock:
            if self.loaded:
                return
            self._load()
            self.loaded = True

    def _load(self) -> None:
        import onnxruntime as rt
        from omegaconf import OmegaConf

        from src.asr.onnx_engine import ONNX_VARIANT, _device_of, _download, _providers
        from src.config import MODEL_CACHE_DIR

        onnx_dir = Path(MODEL_CACHE_DIR) / "onnx"
        for name in self.files(ONNX_VARIANT):
            _download(f"{V4_ONNX_BASE_URL}/{name}", onnx_dir / name)

        p = self.prefix
        cfg = OmegaConf.load(onnx_dir / f"{p}.yaml")
        manifest = json.loads((onnx_dir / f"{p}.streaming.json").read_text())

        self.featurizer = NumpyFeatureExtractor(
            **{k: v for k, v in cfg.preprocessor.items() if k != "_target_"}
        )
        self.n_mels = int(cfg.preprocessor.features)
        self.subsampling = int(manifest["subsampling_factor"])
        self.frame_shift_ms = float(manifest["frame_shift_ms"])
        self.encoder_dim = int(manifest["encoder_dim"])
        self.contexts = {int(c.future_context_ms): int(c.left_context) for c in cfg.streaming.contexts}
        self._front_spec = manifest["frontend"]["states"]
        self._cache_spec = manifest["states"]

        threads = int(os.getenv("OMP_NUM_THREADS", "0"))

        def options(pool: bool):
            o = rt.SessionOptions()
            o.graph_optimization_level = rt.GraphOptimizationLevel.ORT_ENABLE_ALL
            o.log_severity_level = 3
            if not pool:
                o.intra_op_num_threads = 1
            elif threads > 0:
                o.intra_op_num_threads = threads
            # Потоки пула ORT после работы ещё какое-то время крутятся вхолостую
            # в ожидании следующей задачи. В потоковом режиме шаг вызывается
            # несколько раз в секунду, и это вращение съедало в 2.5–3 раза
            # больше процессора, чем сам счёт (замер: 5.3 против 2.0 ядра на шаге
            # 160 мс), не ускоряя шаг. На скорость «файла целиком» не влияет.
            o.add_session_config_entry("session.intra_op.allow_spinning", "0")
            return o

        # В потоковом режиме за шаг вызываются три сессии подряд. Полноценный
        # пул потоков нужен только энкодеру (frontend + step); головы — крошечные
        # сети, им хватает одного потока, а лишние пулы только мешают друг другу.
        opts = options(pool=True)
        front_opts = options(pool=True)
        head_opts = options(pool=False)
        providers = _providers(rt)
        cpu = ["CPUExecutionProvider"]

        step_path = onnx_dir / f"{p}_stream_step{ONNX_VARIANT}.onnx"
        self._frontend = rt.InferenceSession(
            str(onnx_dir / f"{p}_stream_frontend.onnx"), providers=providers, sess_options=front_opts
        )
        self._step = rt.InferenceSession(str(step_path), providers=providers, sess_options=opts)
        self.device = _device_of(self._step)
        if os.getenv("DEVICE", "auto").lower() == "cuda" and self.device != "cuda":
            raise RuntimeError(
                "DEVICE=cuda but the ONNX session fell back to CPU: no usable GPU "
                "(run with --gpus all and a matching NVIDIA driver / cuDNN 9)"
            )
        self._front_inputs = [n.name for n in self._frontend.get_inputs()]
        self._step_inputs = [n.name for n in self._step.get_inputs()]

        # Головы — крошечные сети; RNN-T-декодер дёргает их сотни раз на
        # фразу, поэтому они всегда на CPU (как и у v3).
        for head in HEADS:
            if self.is_rnnt:
                self._heads[head] = [
                    rt.InferenceSession(
                        str(onnx_dir / f"{p}_{head}_{part}.onnx"), providers=cpu, sess_options=head_opts
                    )
                    for part in ("decoder", "joint")
                ]
                self.tokenizers[head] = _Tokenizer(str(onnx_dir / f"{p}_{head}_tokenizer.model"), None)
                self._pred_hidden = int(cfg.heads[head].decoder.pred_hidden)
                self._pred_layers = int(cfg.heads[head].decoder.pred_rnn_layers)
                self._max_symbols = int(cfg.decodings[head].get("max_symbols_per_step", 10))
            else:
                self._heads[head] = [
                    rt.InferenceSession(
                        str(onnx_dir / f"{p}_{head}_ctc.onnx"), providers=cpu, sess_options=head_opts
                    )
                ]
                self.tokenizers[head] = _Tokenizer(None, list(cfg.decodings[head].vocabulary))
            self.blank[head] = len(self.tokenizers[head])

        logger.info(
            f"GigaAM-v4 '{self.family}{ONNX_VARIANT}' loaded "
            f"({step_path.stat().st_size >> 20} MB) on {self.device}"
        )

    def unload(self) -> None:
        with self.lock:
            self._frontend = self._step = None
            self._heads = {}
            self.tokenizers = {}
            self.loaded = False

    # --------------------------------------------------------------- encoder

    def zero_front(self) -> List[np.ndarray]:
        return [np.zeros(s["shape"], dtype=s["dtype"]) for s in self._front_spec]

    def zero_caches(self) -> List[np.ndarray]:
        return [np.zeros(s["shape"], dtype=s["dtype"]) for s in self._cache_spec]

    def run_encoder(
        self,
        mel: np.ndarray,
        context_frames: int,
        front: List[np.ndarray],
        caches: List[np.ndarray],
        position: int,
        valid: int,
        pad_to: Optional[int] = None,
    ):
        """
        Один вызов frontend + step. `mel` — (n_mels, T); дополняется нулями до
        кратности `pad_to` (по умолчанию — коэффициенту прореживания), реальная
        длина передаётся отдельно. Возвращает
        (encoded (D, n), front, caches, position, valid).
        """
        count = mel.shape[1]
        multiple = pad_to or self.subsampling
        physical = (count + multiple - 1) // multiple * multiple
        if physical != count:
            mel = np.pad(mel, ((0, 0), (0, physical - count)))
        feeds = dict(zip(self._front_inputs, [mel[None], np.array([count], dtype=np.int64), *front]))
        pre, pre_len, *next_front = self._frontend.run(None, feeds)

        values = [
            pre,
            pre_len,
            np.array([context_frames], dtype=np.int64),
            np.array([position], dtype=np.int64),
            np.array([valid], dtype=np.int64),
            *caches,
        ]
        encoded, enc_len, next_pos, next_valid, *next_caches = self._step.run(
            None, dict(zip(self._step_inputs, values))
        )
        next_caches = [
            np.ascontiguousarray(c, dtype=s["dtype"]) for c, s in zip(next_caches, self._cache_spec)
        ]
        n = int(enc_len[0])
        return encoded[0, :, :n], next_front, next_caches, int(next_pos[0]), int(next_valid[0])

    def encode(self, feats: np.ndarray) -> np.ndarray:
        """Весь отрезок с полным контекстом: (n_mels, T) -> (D, T')."""
        encoded, *_ = self.run_encoder(
            feats, -1, self.zero_front(), self.zero_caches(), 0, 0
        )
        return encoded

    def open_stream(self, context_ms: int) -> V4Stream:
        return V4Stream(self, context_ms)

    # -------------------------------------------------------------- decoding

    def decode(self, head: str, encoded: np.ndarray, state: DecodeState) -> None:
        """Дописывает в `state` токены и их кадры для новых кадров энкодера."""
        if encoded.shape[1] == 0:
            return
        if self.is_rnnt:
            self._decode_rnnt(head, encoded, state)
        else:
            self._decode_ctc(head, encoded, state)

    def _decode_ctc(self, head: str, encoded: np.ndarray, state: DecodeState) -> None:
        (log_probs,) = self._heads[head][0].run(None, {"encoded": encoded[None]})
        labels = log_probs[0].argmax(axis=-1)
        blank = self.blank[head]
        prev = blank if state.previous is None else state.previous
        # Схлопывание повторов: метка считается, если она не blank и отличается
        # от предыдущей (в том числе от последней метки прошлого куска).
        shifted = np.empty_like(labels)
        shifted[0] = prev
        shifted[1:] = labels[:-1]
        keep = np.nonzero((labels != blank) & (labels != shifted))[0]
        state.tokens.extend(labels[keep].tolist())
        state.frames.extend((keep + state.frame_offset).tolist())
        state.previous = int(labels[-1])
        state.frame_offset += len(labels)

    def _decode_rnnt(self, head: str, encoded: np.ndarray, state: DecodeState) -> None:
        pred_sess, joint_sess = self._heads[head]
        blank = self.blank[head]
        t_max = encoded.shape[1]
        enc = encoded[None]                       # (1, D, T)
        pos = 0
        while pos < t_max:
            if state.prediction is None:
                if state.previous is None:
                    label = np.array([[blank]], dtype=np.int64)
                    h = np.zeros((self._pred_layers, 1, self._pred_hidden), dtype=np.float32)
                    c = np.zeros_like(h)
                else:
                    label = np.array([[state.previous]], dtype=np.int64)
                    h, c = state.hidden
                dec, ho, co = pred_sess.run(None, {"x": label, "hi": h, "ci": c})
                state.prediction = dec.swapaxes(1, 2)        # (1, H, 1)
                state.prediction_hidden = (ho, co)

            count = min(_JOINT_WINDOW, t_max - pos)
            (joint,) = joint_sess.run(
                None, {"enc": enc[:, :, pos:pos + count], "dec": state.prediction}
            )
            labels = joint[0, :, 0, :].argmax(axis=-1)
            hits = np.nonzero(labels != blank)[0]
            if not len(hits):
                pos += count
                state.repeats = 0
                continue
            delta = int(hits[0])
            pos += delta
            state.repeats = 1 if delta else state.repeats + 1
            token = int(labels[delta])
            state.tokens.append(token)
            state.frames.append(pos + state.frame_offset)
            state.previous = token
            state.hidden = state.prediction_hidden
            state.prediction = state.prediction_hidden = None
            if state.repeats >= self._max_symbols:
                pos += 1
                state.repeats = 0
        state.frame_offset += t_max


_cores: Dict[str, V4Core] = {}
_cores_lock = threading.Lock()


def get_core(family: str) -> V4Core:
    """Общее ядро семейства: головы e2e и raw берут один и тот же экземпляр."""
    with _cores_lock:
        core = _cores.get(family)
        if core is None:
            core = _cores[family] = V4Core(family)
        return core
