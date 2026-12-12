# Rushia Voice

以 Irodori-TTS-v5-Small 的 Speaker Inversion 克隆 Rushia 聲線（個人專案）。完整流程見 [docs/irodori_tts_v5_small_speaker_inversion.md](docs/irodori_tts_v5_small_speaker_inversion.md)。

## 使用模型

| 角色 | 模型 | 連結 |
| :--- | :--- | :--- |
| TTS 基底（Speaker Inversion 鎖定聲線，主幹凍結） | Irodori-TTS-v5-Small | [Aratako/Irodori-TTS-v5-Small](https://huggingface.co/Aratako/Irodori-TTS-v5-Small) |
| 低延遲推論（4 步 MeanFlow） | Irodori-TTS-v5-Small-MF | [Aratako/Irodori-TTS-v5-Small-MF](https://huggingface.co/Aratako/Irodori-TTS-v5-Small-MF) |
| 音訊 VAE（latent 編碼） | Semantic-DACVAE-Japanese-32dim | [Aratako/Semantic-DACVAE-Japanese-32dim](https://huggingface.co/Aratako/Semantic-DACVAE-Japanese-32dim) |

程式碼基於 [Aratako/Irodori-TTS](https://github.com/Aratako/Irodori-TTS)（MIT）。

## 目錄

| 路徑 | 用途 | 進 git |
| :--- | :--- | :---: |
| `data/raw/` | 零碎語音原檔，持續放入 | 否 |
| `data/clips/` | 切好、過濾後的 3~15 秒 wav | 否 |
| `data/transcripts/` | 日文逐字稿 | 是 |
| `data/manifests/` | `dataset.jsonl`（`train_manifest.jsonl` 與 `*.irodori_index.pt` 是可重新產生的產物，不進 git） | 是 |
| `data/latents/` | `prepare_manifest.py` 編碼出的 latent | 否 |
| `data/eval/` | 評測用固定測試句（5 句與長文） | 是 |
| `refs/` | 階段 0 的 30~40 秒參考拼接檔、`list.txt` | 否 |
| `voices/` | 定案的聲線 embedding 與訓練設定 | 是 |
| `outputs/` | 訓練 checkpoint、測試與評測音訊 | 否 |
| `scripts/` | 資料整理與評測腳本 | 是 |
| `third_party/` | clone 的 `Aratako/Irodori-TTS`（含自己的 `.venv`） | 否 |
| `AI_models/` | 下載的模型權重（v5-Small、v5-Small-MF、Semantic-DACVAE） | 否 |

## 環境

- Python 3.12、`uv`、`ffmpeg`；GPU 走 `cu128`（torch 2.10.0+cu128）。
- Irodori-TTS 環境：`cd third_party/Irodori-TTS && uv sync --extra cu128`（已完成）。
- 資料整理腳本（`link_clips.py`、`build_dataset.py`、`make_ref.py`）只用標準函式庫，用任何 Python 3.12 執行即可。
- `prepare_manifest.py` 讀音訊需要 FFmpeg **shared** 版 DLL（torchcodec；系統內的靜態版 ffmpeg 不行）：解壓到 `third_party/ffmpeg-shared/`（FFmpeg 4~8，已被 gitignore），執行時才臨時加進 PATH。
- 評測腳本（`bench_infer.py`、`score_quality.py`）需要各自的 venv，用法見腳本開頭說明。

## 資料整理

語音前處理使用 [young878787/TTSizer](https://github.com/young878787/TTSizer)（fork 自 [taresh18/TTSizer](https://github.com/taresh18/TTSizer)）。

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

## 訓練與定案

官方食譜 `configs/train_v5_small_speaker_inversion.yaml`（3000 步、batch 16、AdamW、lr 0.01），不帶 caption 與 `speaker_id`。資料為 TTSizer 的 neutral T1，11631 段、18 小時。RTX 5060 Ti 16GB 約 1.2~1.4 秒／步，峰值顯存 11.4GB，全程約 1 小時。

主觀試聽定案 **step 1250**：[voices/rushia.step1250.speaker.safetensors](voices/rushia.step1250.speaker.safetensors)（訓練設定同目錄）。

## 推理

用 MF（4 步）模型搭配定案 embedding，不需合併權重：

```bash
cd third_party/Irodori-TTS
uv run --no-sync python infer.py \
  --checkpoint ../../AI_models/Irodori-TTS-v5-Small-MF/model.safetensors \
  --codec-repo ../../AI_models/Semantic-DACVAE-Japanese-32dim/weights.pth \
  --model-precision bf16 \
  --ref-embed ../../voices/rushia.step1250.speaker.safetensors \
  --text "こんばんは！今日も配信に来てくれてありがとう。" --output-wav ../../outputs/out.wav
```

實測（暖機後、單機 `synthesize`，含官方浮水印）：

| 版本 | 4.4 秒短句 | 23 秒長文 | 長文 RTF | 峰值顯存 |
| :--- | :---: | :---: | :---: | :---: |
| RF 40 步 bf16 | 2.70 s | 3.15 s | 0.137 | 5.4 GB |
| **MF 4 步 bf16（採用）** | **0.62 s** | **0.96 s** | **0.042** | 5.4 GB |
| MF + fp8／int8 weight-only | 0.71~0.76 s | 1.05~1.07 s | 0.046~0.047 | 4.5 GB |
| MF + fp8-dynamic | 2.50 s | 2.95 s | 0.128 | 4.6 GB |

這張卡上量化沒有加速（只省約 0.9GB 顯存），所以不量化，與計畫書 §六.2 的建議不同。`infer.py` 每次都是新 process，數字會含暖機，不能拿來和上表比；要重現表中數字用 `scripts/bench_infer.py`。

品質以 `scripts/score_quality.py` 對本人 centroid 的 CAM++ 相似度與 ASR CER 輔助，兩者差異都不足以排名（見腳本說明的限制），最終仍以耳朵判斷。

## 部署

串流服務（Irodori-TTS-Server）的設定見 [計畫書 §六.4](docs/irodori_tts_v5_small_speaker_inversion.md)，**尚未實際部署測試**。

## 致謝

- [Aratako](https://github.com/Aratako)：Irodori-TTS 與上述 v5 系列模型、Semantic-DACVAE 權重。
- [taresh18](https://github.com/taresh18)：[TTSizer](https://github.com/taresh18/TTSizer) 原作者（本專案使用其 fork：[young878787/TTSizer](https://github.com/young878787/TTSizer)）。
- Irodori-TTS 所參考／使用的研究與工具：[Echo-TTS](https://jordandarefsky.com/blog/2025/echo/)、[dots.tts](https://github.com/studio-dots-ai/dots.tts)、[DACVAE](https://github.com/facebookresearch/dacvae)、[SilentCipher](https://github.com/sony/silentcipher)。
- 感謝所有為開源 TTS 社群貢獻的作者。
