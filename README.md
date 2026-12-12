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
| `third_party/` | clone 的 `Aratako/Irodori-TTS`（含自己的 `.venv`） | 否 |
| `AI_models/` | 下載的模型權重（v5-Small、v5-Small-MF、Semantic-DACVAE） | 否 |

## 環境

- Python 3.12、`uv`、`ffmpeg`；GPU 走 `cu128`（torch 2.10.0+cu128）。
- Irodori-TTS 環境：`cd third_party/Irodori-TTS && uv sync --extra cu128`（已完成）。
- `scripts/` 只用標準函式庫，用任何 Python 3.12 執行即可。

## 資料整理

每個 `data/clips/xxx.wav`（PCM wav）搭配同名 `xxx.txt`（UTF-8 逐字稿）。

```bash
# 0. 從 TTSizer 清單以硬連結接入（不複製；需同一 NTFS 磁碟區）
python scripts/link_clips.py --list D:/TTSizer/output/manifests/neutral_T1.list --root D:/TTSizer
# 1. 產生 prepare_manifest.py 的輸入 JSONL（文字正規化由官方腳本處理）
python scripts/build_dataset.py            # → data/manifests/dataset.jsonl
# 2. 階段 0：30~40 秒參考音（給 --metadata 依 cos_sim 排序挑，否則隨機）
python scripts/make_ref.py --metadata D:/TTSizer/output/metadata/master_metadata.jsonl
                                           # → refs/ref_35s_concat.wav、refs/ref_35s_list.txt
```
