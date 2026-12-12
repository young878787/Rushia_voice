"""同一 process 載入一次模型、暖機後計時，並輸出各版本音檔（5 句 + 長文）供試聽與打分。

需用 Irodori-TTS 的 venv 執行（用到 torch 與 irodori_tts）：
  uv run --project third_party/Irodori-TTS --no-sync python scripts/bench_infer.py
  uv run --project third_party/Irodori-TTS --no-sync python scripts/bench_infer.py --variant mf4_bf16=AI_models/Irodori-TTS-v5-Small-MF/model.safetensors

計時為暖機 1 次後取 3 次中位數，含官方預設的浮水印階段。
"""

from __future__ import annotations

import argparse
import gc
import json
import statistics
import sys
from pathlib import Path

from common import REPO_ROOT, rel_posix

DEFAULT_VARIANTS = {
    "rf40_bf16": "AI_models/Irodori-TTS-v5-Small/model.safetensors",
    "mf4_bf16": "AI_models/Irodori-TTS-v5-Small-MF/model.safetensors",
}
CODEC = "AI_models/Semantic-DACVAE-Japanese-32dim/weights.pth"
EMBED = "voices/rushia.step1250.speaker.safetensors"
RUNS = 3


def bench_variant(name: str, checkpoint: Path, args: argparse.Namespace, texts: dict[str, str]) -> dict:
    import torch
    from irodori_tts.audio_io import save_wav
    from irodori_tts.inference_runtime import InferenceRuntime, RuntimeKey
    from irodori_tts.request import SamplingRequest

    runtime = InferenceRuntime.from_key(
        RuntimeKey(
            checkpoint=str(checkpoint),
            model_device="cuda",
            model_precision="bf16",
            codec_repo=str(args.codec),
            codec_device="cuda",
        )
    )

    def synth(text: str):
        return runtime.synthesize(SamplingRequest(text=text, ref_embed=str(args.embed), seed=0), log_fn=None)

    synth(texts["s1"])  # 暖機（CUDA kernel、cache）
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    result: dict = {"meanflow": runtime.is_meanflow}
    for label in ("s1", "long"):
        totals: list[float] = []
        seconds = 0.0
        for _ in range(RUNS):
            r = synth(texts[label])
            torch.cuda.synchronize()
            totals.append(r.total_to_decode)
            seconds = r.audio.shape[-1] / r.sample_rate
        median = statistics.median(totals)
        result[label] = {"total_med_s": round(median, 3), "audio_s": round(seconds, 2), "rtf": round(median / seconds, 3)}
    result["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 1024**3, 2)

    out = args.out_dir / name
    out.mkdir(parents=True, exist_ok=True)
    for label, text in texts.items():
        r = synth(text)
        save_wav(out / f"{label}.wav", r.audio, r.sample_rate)

    runtime.unload()
    gc.collect()
    torch.cuda.empty_cache()
    return result


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--variant", action="append", metavar="NAME=CHECKPOINT", help="可重複；預設 RF 40 步與 MF 4 步")
    p.add_argument("--embed", type=Path, default=REPO_ROOT / EMBED)
    p.add_argument("--codec", type=Path, default=REPO_ROOT / CODEC)
    p.add_argument("--sentences", type=Path, default=REPO_ROOT / "data" / "eval" / "test_sentences.txt")
    p.add_argument("--long-text", type=Path, default=REPO_ROOT / "data" / "eval" / "long_text.txt")
    p.add_argument("--out-dir", type=Path, default=REPO_ROOT / "outputs" / "bench")
    args = p.parse_args()

    sys.path.insert(0, str(REPO_ROOT / "third_party" / "Irodori-TTS"))
    variants = dict(v.split("=", 1) for v in args.variant) if args.variant else DEFAULT_VARIANTS
    sentences = args.sentences.read_text(encoding="utf-8").splitlines()
    texts = {f"s{i}": s for i, s in enumerate(sentences, 1)}
    texts["long"] = args.long_text.read_text(encoding="utf-8").strip()

    results = {}
    for name, ckpt in variants.items():
        path = Path(ckpt) if Path(ckpt).is_absolute() else REPO_ROOT / ckpt
        results[name] = bench_variant(name, path, args, texts)
        print(name, json.dumps(results[name], ensure_ascii=False), flush=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_json = args.out_dir / "results.json"
    out_json.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"✅ {rel_posix(out_json)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
