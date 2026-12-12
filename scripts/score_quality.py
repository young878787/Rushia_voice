"""對生成音檔打分：CAM++ 對本人 centroid 的聲紋相似度，以及 Qwen3-ASR-JA 轉錄後的 CER。

需用 TTSizer 的 venv 執行（用到它的 onnxruntime、qwen_asr 與模型，TTSizer 本身唯讀）：
  D:/TTSizer/.venv/Scripts/python.exe scripts/score_quality.py --group mf4=outputs/bench/mf4_bf16 --group rf40=outputs/bench/rf40_bf16

每個 --group 的資料夾放 s1.wav…s5.wav（對應 data/eval/test_sentences.txt），可另放 long.wav（對應 long_text.txt）。
注意：
- centroid 由 TTSizer 的 v008 片段建成，參考音含 v008 片段的版本會天生偏高，不能直接當優劣依據。
- CER 的錯誤多來自 ASR 對罕見詞（例如マシュマロ）的誤聽；句數少時差異不具統計意義。
"""

from __future__ import annotations

import argparse
import json
import sys
import unicodedata
from pathlib import Path

from common import REPO_ROOT, rel_posix

NUM_SENTENCES = 5


def norm(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKC", text) if not c.isspace() and not unicodedata.category(c).startswith("P"))


def edit_distance(a: str, b: str) -> int:
    row = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, cb in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (ca != cb))
    return row[-1]


def cer(hyps: list[str], refs: list[str]) -> float:
    errors = sum(edit_distance(norm(h), norm(t)) for h, t in zip(hyps, refs, strict=True))
    return errors / sum(len(norm(t)) for t in refs)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--group", action="append", required=True, metavar="NAME=DIR")
    p.add_argument("--ttsizer", type=Path, default=Path("D:/TTSizer"))
    p.add_argument("--sentences", type=Path, default=REPO_ROOT / "data" / "eval" / "test_sentences.txt")
    p.add_argument("--long-text", type=Path, default=REPO_ROOT / "data" / "eval" / "long_text.txt")
    p.add_argument("--out", type=Path, default=REPO_ROOT / "outputs" / "bench" / "quality.json")
    args = p.parse_args()

    import numpy as np
    import onnxruntime as ort
    import soundfile as sf
    import torch
    import torchaudio
    import torchaudio.compliance.kaldi as kaldi
    from qwen_asr import Qwen3ASRModel

    centroid = np.load(args.ttsizer / "output" / "metadata" / "target_speaker_centroid.npy").astype(np.float32)
    onnx = args.ttsizer / "AI_models" / "campplus" / "3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx"
    session = ort.InferenceSession(str(onnx), providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name

    def load16k(path: Path):
        wave, sr = sf.read(str(path), dtype="float32", always_2d=True)
        return torchaudio.functional.resample(torch.from_numpy(wave.mean(axis=1)), sr, 16000).numpy()

    def cos_to_centroid(wave) -> float:
        feat = kaldi.fbank(torch.from_numpy(wave).unsqueeze(0), num_mel_bins=80, sample_frequency=16000, dither=0.0)
        feat = (feat - feat.mean(0, keepdim=True)).numpy()
        emb = session.run(None, {input_name: feat[None].astype(np.float32)})[0][0]
        return float(np.dot(emb, centroid) / (np.linalg.norm(emb) * np.linalg.norm(centroid)))

    sentences = args.sentences.read_text(encoding="utf-8").splitlines()[:NUM_SENTENCES]
    texts = [*sentences, args.long_text.read_text(encoding="utf-8").strip()]
    asr = Qwen3ASRModel.from_pretrained(
        str(args.ttsizer / "AI_models" / "qwen3_asr_1.7b_ja"),
        dtype=torch.bfloat16,
        device_map="cuda:0",
        max_inference_batch_size=4,
        max_new_tokens=512,
    )

    results = {}
    for spec in args.group:
        name, _, folder = spec.partition("=")
        files = [Path(folder) / f"s{i}.wav" for i in range(1, NUM_SENTENCES + 1)]
        if (Path(folder) / "long.wav").is_file():
            files.append(Path(folder) / "long.wav")
        waves = [load16k(f) for f in files]
        coss = [cos_to_centroid(w) for w in waves]
        hyps = [r.text for r in asr.transcribe(audio=[(w, 16000) for w in waves])]
        results[name] = {
            "cos_5": round(float(np.mean(coss[:NUM_SENTENCES])), 4),
            "cer_5": round(cer(hyps[:NUM_SENTENCES], texts[:NUM_SENTENCES]), 4),
            "cos_each": [round(c, 3) for c in coss],
            "hyps": hyps,
        }
        print(name, {k: v for k, v in results[name].items() if k != "hyps"}, flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"✅ {rel_posix(args.out)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
