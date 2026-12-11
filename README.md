# Rushia Voice

以 Irodori-TTS-v5-Small 的 Speaker Inversion 克隆 Rushia 聲線（個人專案）。完整流程見 [docs/irodori_tts_v5_small_speaker_inversion.md](docs/irodori_tts_v5_small_speaker_inversion.md)。

## 目錄

| 路徑 | 用途 | 進 git |
| :--- | :--- | :---: |
| `data/raw/` | 零碎語音原檔，持續放入 | 否 |
| `data/clips/` | 切好、過濾後的 3~15 秒 wav | 否 |
| `data/transcripts/` | 日文逐字稿 | 是 |
| `data/manifests/` | `train_manifest.jsonl` | 是 |
| `refs/` | 階段 0 的 30~40 秒參考拼接檔、`list.txt` | 否 |
| `outputs/` | `.speaker.safetensors`、測試音訊 | 否 |
| `scripts/` | 資料整理腳本 | 是 |
| `third_party/` | clone 的 `Aratako/Irodori-TTS` | 否 |

## 環境

- Python 3.12+、`uv`、`ffmpeg`；GPU 走 `cu128`。
- `third_party/Irodori-TTS` 尚未 clone（待資料備齊後再 `uv sync --extra cu128`）。
