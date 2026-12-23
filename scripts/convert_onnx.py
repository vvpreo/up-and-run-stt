#!/usr/bin/env python3
"""
Конвертация весов GigaAM (.ckpt с CDN Сбера) в ONNX + int8-квантизация.

Требует PyTorch + onnx + onnxruntime, поэтому запускается в контейнере
(или окружении) с torch — публичный ONNX-образ сервиса конвертировать
не умеет и скачивает уже готовые файлы:

    docker exec up-and-run-stt pip install --user onnx onnxruntime
    docker exec up-and-run-stt python /tmp/convert_onnx.py \
        --out /app/data/onnx --cache /app/data/gigaam

Результат для v3 — раскладка, совместимая с vendored `gigaam.onnx_utils.load_onnx`
и с комьюнити-репозиторием istupakov/gigaam-v3-onnx:
    {name}.onnx / {name}_encoder|_decoder|_joint.onnx (RNNT) + {name}.yaml
    + {name}.int8.onnx (квантизованные варианты)

GigaAM-v4 (`--variants v4_ctc,v4_rnnt`)
---------------------------------------
v4 нет в vendored-копии gigaam: нужен свежий апстрим и torch, в котором ещё
есть TorchScript (`torch.jit.trace`, им экспортируется часть графов) —
проверено на torch 2.8.0. Отдельное окружение:

    uv venv .tmp/v4/torch-venv --python 3.12
    uv pip install --python .tmp/v4/torch-venv/bin/python \
        --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match \
        torch==2.8.0 torchaudio==2.8.0 \
        "gigaam @ git+https://github.com/salute-developers/GigaAM@323ca6982c2238f9a7dd728e769dce09e1bcb908"
    .tmp/v4/torch-venv/bin/python scripts/convert_onnx.py \
        --variants v4_ctc,v4_rnnt --out _localonly/models/onnx --cache .tmp/v4/cache

У v4 экспортируется «потоковый» набор с динамическим контекстом
(`GigaAMStreaming.to_onnx(dynamic_context=True)`): один step-граф работает и
с полным контекстом (весь файл), и по шагам 160/320/640 мс. Сервису нужны:
    {p}.yaml, {p}.streaming.json, {p}_stream_frontend.onnx, {p}_stream_step.onnx
    + головы: {p}_{e2e,raw}_ctc.onnx  либо  {p}_{e2e,raw}_{decoder,joint}.onnx
      и {p}_{e2e,raw}_tokenizer.model            (p = v4_ctc_dynamic / v4_rnnt_dynamic)
Цельный граф и `advance`, которые апстрим пишет заодно, сервису не нужны и
в выходной каталог не попадают.
"""

import argparse
import shutil
import tempfile
from pathlib import Path

import gigaam
from onnxruntime.quantization import QuantType, quantize_dynamic

ASR_VARIANTS = ["v3_e2e_ctc", "v3_ctc", "v3_e2e_rnnt", "v3_rnnt"]
V4_FAMILIES = ["v4_ctc", "v4_rnnt"]


def v4_files(family: str) -> list:
    """Файлы семейства v4, которые нужны сервису (см. src/asr/v4_core.py)."""
    p = f"{family}_dynamic"
    names = [f"{p}.yaml", f"{p}.streaming.json", f"{p}_stream_frontend.onnx", f"{p}_stream_step.onnx"]
    for head in ("e2e", "raw"):
        if family.endswith("rnnt"):
            names += [f"{p}_{head}_decoder.onnx", f"{p}_{head}_joint.onnx", f"{p}_{head}_tokenizer.model"]
        else:
            names.append(f"{p}_{head}_ctc.onnx")
    return names


def convert_v4(family: str, out_dir: str, cache_dir: str) -> None:
    print(f"=== {family}: loading (weights download on first use) ===", flush=True)
    stream = gigaam.load_model(
        family, fp16_encoder=False, use_flash=False, device="cpu",
        download_root=cache_dir, streaming=True,
    )
    with tempfile.TemporaryDirectory(dir=out_dir) as tmp:
        print(f"=== {family}: exporting streaming set (dynamic context) ===", flush=True)
        stream.to_onnx(tmp, dynamic_context=True)
        for name in v4_files(family):
            shutil.move(str(Path(tmp) / name), str(Path(out_dir) / name))
    del stream

    step = Path(out_dir) / f"{family}_dynamic_stream_step.onnx"
    target = step.with_name(step.name.replace(".onnx", ".int8.onnx"))
    if not target.exists():
        print(f"=== quantizing {step.name} -> {target.name} ===", flush=True)
        quantize_dynamic(str(step), str(target), weight_type=QuantType.QInt8)


def convert(name: str, out_dir: str, cache_dir: str) -> None:
    if name in V4_FAMILIES:
        convert_v4(name, out_dir, cache_dir)
        return
    print(f"=== {name}: loading (weights download on first use) ===", flush=True)
    model = gigaam.load_model(
        name,
        fp16_encoder=False,
        use_flash=False,
        device="cpu",
        download_root=cache_dir,
    )
    print(f"=== {name}: exporting to ONNX ===", flush=True)
    model.to_onnx(out_dir)
    del model

    # int8-квантизация каждого экспортированного файла варианта
    for f in sorted(Path(out_dir).glob(f"{name}*.onnx")):
        if ".int8." in f.name:
            continue
        target = f.with_name(f.name.replace(".onnx", ".int8.onnx"))
        if target.exists():
            continue
        print(f"=== quantizing {f.name} -> {target.name} ===", flush=True)
        quantize_dynamic(str(f), str(target), weight_type=QuantType.QInt8)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="/app/data/onnx")
    parser.add_argument("--cache", default="/app/data/gigaam")
    parser.add_argument(
        "--variants", default=",".join(ASR_VARIANTS + ["emo"]),
        help="через запятую; по умолчанию все ASR v3 + emo. v4: v4_ctc,v4_rnnt (см. шапку)",
    )
    args = parser.parse_args()

    Path(args.out).mkdir(parents=True, exist_ok=True)
    for name in [v.strip() for v in args.variants.split(",") if v.strip()]:
        convert(name, args.out, args.cache)

    print("=== DONE ===", flush=True)
    for f in sorted(Path(args.out).iterdir()):
        print(f"  {f.name}  {f.stat().st_size >> 20} MB", flush=True)


if __name__ == "__main__":
    main()
