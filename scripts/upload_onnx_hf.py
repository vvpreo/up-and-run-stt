#!/usr/bin/env python3
"""
Заливка сконвертированных ONNX-весов GigaAM на Hugging Face Hub.

Запуск в контейнере (веса в томе) с токеном в env:
    docker exec up-and-run-stt pip install --user huggingface_hub
    docker exec -e HF_TOKEN=... up-and-run-stt python /tmp/upload_onnx_hf.py \
        --repo vvpreo/gigaam-v3-onnx --dir /app/data/onnx

GigaAM-v4 лежит в отдельном репозитории, набор файлов и карточка выбираются
по имени репозитория (или явно: --family v4):
    HF_TOKEN=... python scripts/upload_onnx_hf.py \
        --repo vvpreo/gigaam-v4-onnx --dir /path/to/onnx

Токен нужен с правом Write. Репозиторий создаётся, если его нет.
"""

import argparse
import os
from pathlib import Path

from huggingface_hub import HfApi

README = """---
license: mit
language: [ru]
tags: [asr, speech-recognition, gigaam, onnx, russian]
---

# GigaAM v3 — ONNX weights (+ int8) + GigaAMEmo

ONNX-конвертация моделей **GigaAM v3** (SberDevices, MIT) для инференса на
ONNX Runtime без PyTorch, плюс модель эмоций **GigaAMEmo**.

Сконвертировано из официальных чекпойнтов
(`cdn.chatwm.opensmodel.sberdevices.ru/GigaAM`) скриптом
[`scripts/convert_onnx.py`](https://github.com/vvpreo/up-and-run-stt) проекта
up-and-run-stt (vendored `gigaam.to_onnx()` + `onnxruntime.quantization.quantize_dynamic`).
Раскладка файлов совместима с `gigaam.onnx_utils.load_onnx`.

| Модель | Файлы | Назначение |
|---|---|---|
| `v3_e2e_ctc` | `.onnx` / `.int8.onnx` + `.yaml` | ASR, пунктуация+нормализация, самый быстрый |
| `v3_e2e_rnnt` | `_encoder/_decoder/_joint` (+int8) + `.yaml` | ASR, лучшее качество |
| `v3_ctc`, `v3_rnnt` | аналогично | ASR без пунктуации |
| `emo` | `.onnx` / `.int8.onnx` + `.yaml` | эмоции: angry/sad/neutral/positive |

Токенизаторы (sentencepiece, для `*_e2e_*`) скачиваются с CDN SberDevices:
`{name}_tokenizer.model`.

Используется сервисом [up-and-run-stt](https://hub.docker.com/) — русский STT
с OpenAI-совместимым API в одном Docker-образе.

Лицензия — MIT (наследуется от GigaAM, SberDevices).
"""

README_V4 = """---
license: mit
language: [ru, en]
tags: [asr, speech-recognition, gigaam, onnx, russian, english, streaming]
---

# GigaAM-v4 — ONNX weights (+ int8)

ONNX-конвертация моделей **GigaAM-v4** (SberDevices, MIT; русский и английский)
для инференса на ONNX Runtime без PyTorch. Один набор файлов обслуживает и
распознавание целого файла, и потоковый режим с шагом 160 / 320 / 640 мс.

Сконвертировано из официальных чекпойнтов GigaAM-v4 штатным экспортом
`GigaAMStreaming.to_onnx(dynamic_context=True)` из
[salute-developers/GigaAM](https://github.com/salute-developers/GigaAM)
(коммит `323ca6982c2238f9a7dd728e769dce09e1bcb908`, torch 2.8.0) скриптом
[`scripts/convert_onnx.py`](https://github.com/vvpreo/up-and-run-stt) проекта
up-and-run-stt. Тексты сверены с исходным torch-кодом: 480 из 480 совпали
(30 записей, оба семейства, обе головы, целый файл и три шага потока).

## Файлы

Два семейства, в каждом — общий энкодер и две головы: `e2e` (пунктуация,
регистр, числа цифрами) и `raw` (сырой текст).

| Семейство | Файлы | Имена моделей в up-and-run-stt |
|---|---|---|
| `v4_ctc_dynamic` | `_stream_frontend.onnx`, `_stream_step.onnx`, `_e2e_ctc.onnx`, `_raw_ctc.onnx`, `.yaml`, `.streaming.json` | `v4_e2e_ctc`, `v4_ctc` |
| `v4_rnnt_dynamic` | `_stream_frontend.onnx`, `_stream_step.onnx`, `_{e2e,raw}_decoder.onnx`, `_{e2e,raw}_joint.onnx`, `_{e2e,raw}_tokenizer.model`, `.yaml`, `.streaming.json` | `v4_e2e_rnnt`, `v4_rnnt` |

`_stream_step.onnx` — энкодер (fp32, 904 МБ). Граф один на оба режима: вход
`context_frames=-1` даёт проход с полным контекстом по целой записи, значения
из `.streaming.json` — потоковый шаг. `_stream_step.int8.onnx` — тот же граф с
динамической квантизацией (229 МБ) для CPU: память около 0,7 ГБ вместо 1,6 ГБ,
ошибок на целых записях больше примерно на 3–5 %, в потоке — на 10 %. На CUDA
используйте fp32.

Предобработка та же, что у GigaAM v3: 16 кГц, 64 мел-фильтра, окно 320,
шаг 160.

Используется сервисом [up-and-run-stt](https://github.com/vvpreo/up-and-run-stt) —
локальное распознавание речи с OpenAI-совместимым API в одном Docker-образе.

Лицензия — MIT (наследуется от GigaAM, SberDevices).
"""

LICENSE_NOTE = """MIT License

Derived from GigaAM (Copyright SberDevices, MIT License):
https://github.com/salute-developers/GigaAM

Conversion artifacts (ONNX export + int8 quantization) are distributed
under the same MIT terms.
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default="vvpreo/gigaam-v3-onnx")
    parser.add_argument("--dir", default="/app/data/onnx")
    parser.add_argument(
        "--family", choices=["v3", "v4"], default=None,
        help="which set of files and model card to upload (default: by repo name)",
    )
    args = parser.parse_args()
    family = args.family or ("v4" if "v4" in args.repo else "v3")

    token = os.environ["HF_TOKEN"]
    api = HfApi(token=token)
    api.create_repo(args.repo, repo_type="model", exist_ok=True)

    src = Path(args.dir)
    api.upload_file(
        path_or_fileobj=(README_V4 if family == "v4" else README).encode(),
        path_in_repo="README.md", repo_id=args.repo,
    )
    api.upload_file(
        path_or_fileobj=LICENSE_NOTE.encode(), path_in_repo="LICENSE",
        repo_id=args.repo,
    )
    # Каталог весов общий для v3 и v4 — в каждый репозиторий уходит только своё.
    if family == "v4":
        patterns = dict(allow_patterns=["v4_*"])
    else:
        patterns = dict(allow_patterns=["*.onnx", "*.yaml"], ignore_patterns=["v4_*"])
    api.upload_folder(folder_path=str(src), repo_id=args.repo, **patterns)
    print(f"Uploaded to https://huggingface.co/{args.repo}")


if __name__ == "__main__":
    main()
