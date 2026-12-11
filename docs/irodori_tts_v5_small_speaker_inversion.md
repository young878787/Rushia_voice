# Irodori-TTS-v5-Small Speaker Inversion 虛擬人直播實戰計畫

本計畫針對**即時日文情感虛擬人直播**場景，採用 **`Aratako/Irodori-TTS-v5-Small`** 的 **Speaker Inversion** 鎖定專屬角色聲線，並直接搭配 **`Irodori-TTS-v5-Small-MF`（4 步 MeanFlow）+ `torchao` FP8/INT8 量化**進行低延遲串流部署。

---

## 一、 為什麼選擇 Speaker Inversion + MeanFlow 路線？

* **保留 100% 情感與動作標籤能力**：凍結 DiT 主幹與 Duration Predictor，只訓練一組專屬聲線向量（`.speaker.safetensors`），完全不破壞原版 v5 的 `Style Caption`、句內標籤（如 `[soft breathy giggle]`、`[pause]`）與 7 種區間控制標籤。
* **無需合併權重、無需重跑 MeanFlow 蒸餾**：不同於 LoRA 必須在 RF 基座合併後重做昂貴的 MeanFlow 蒸餾，Speaker Inversion 產出的獨立向量檔可直接掛載於官方 4 步 `-MF` 模型（以及自行量化後的 FP8/INT8 `-MF` 模型）。
* **資料需求最低、不怕過擬合**：相較於 LoRA，對單人語料量與標註精細度要求低得多，最快上線驗證。

---

## 二、 官方評測證據：為何參考音訊以 30–40 秒多段拼接為準？

根據 `Aratako/Irodori-TTS-v5-Small` 官方模型卡在 **JVS 日文語料庫** 上的聲線相似度評測（條件：FP32、40 steps、Text CFG 3.0、Speaker CFG 5.0）：

| 參考音訊長度（v5-Small） | CAM++ 餘弦相似度 ↑ | CAM++ Top-1 辨識率 ↑ | ERes2Net 餘弦相似度 ↑ | ERes2Net Top-1 辨識率 ↑ |
| :--- | :---: | :---: | :---: | :---: |
| **單段短語音（One clip）** | `0.6942` | `93.96%` | `0.6861` | `90.60%` |
| **約 30 秒拼接（~30s）** | **`0.7709`** | **`99.60%`** | **`0.7603`** | **`98.48%`** |
| **約 60 秒拼接（~60s）** | `0.7793` | `99.84%` | `0.7678` | `99.16%` |
| **120 秒拼接（120s）** | `0.7869` | `99.92%` | `0.7741` | `99.56%` |

### 官方實戰結論
1. **30–40 秒是性價比甜蜜點**：從單段語音拉長到 30 秒，CAM++ Top-1 辨識率即躍升至 **99.60%**；超過 30 秒後僅剩微幅增益。
2. **必須是「多段短句隨機拼接」**：模型在訓練時是從同講者中抽取多段短句隨機拼接（落在 `ref_min_seconds` 與 `ref_max_seconds` 之間）。官方明確提醒**未驗證單一不間斷長錄音的效果**。
3. **避免參考音語氣衝突**：參考音的麥克風底噪、空間殘響與情緒會滲透進生成結果；請優先挑選**乾淨、無 BGM、情緒平穩自然**的片段。

---

## 三、 階段 0：製作固定 30–40 秒多段拼接參考檔（零訓練基準線）

在開始訓練 Speaker Inversion 之前，建議先建立一組固定的 30–40 秒參考音訊基準線，方便後續與 Speaker Inversion 進行 A/B 盲測。

### 1. 選段與拼接原則
* **來源切片**：從角色乾淨人聲中隨機挑選 **6～10 段** 完整短句（每段約 3～6 秒，總長控制在 **30～40 秒**）。
* **品質過濾**：
  * 去伴奏、去遊戲音效、無重疊人聲、無破音尖叫。
  * 建議保留 48kHz / 單聲道 WAV（對應 DACVAE 48kHz 輸出）。
* **兩種使用方式**：
  * **方式 A（多檔傳入，官方推薦）**：直接將 6～10 個 WAV 檔透過 `--ref-wavs clip1.wav clip2.wav ...` 傳入。
  * **方式 B（固定單檔合併）**：若為了外部管線管理方便，可用 `ffmpeg` 將這 6～10 段隨機短句（每段間留 0.2～0.3 秒靜音）合併為單一 `ref_35s_concat.wav`。

```bash
# 範例：使用 ffmpeg 將多段乾淨短句合併為單一 30-40 秒參考音檔（48kHz 單聲道）
# 先建立 list.txt，每行格式：file 'clips/clip_01.wav'
ffmpeg -f concat -safe 0 -i list.txt -ar 48000 -ac 1 ref_35s_concat.wav
```

### 2. 預計算參考音 Latent（降低直播延遲）
直播推論時不要每次都重跑 30–40 秒音訊的 DACVAE 編碼，請事先預計算成 `.pt` latent 檔，推論時透過 `--ref-latents` 或 `Irodori-TTS-Server` 的 `voices.json` 直接載入。

---

## 四、 訓練集樣式與前處理管線

Irodori-TTS v5 使用 `prepare_manifest.py` 將資料集透過 `Aratako/Semantic-DACVAE-Japanese-32dim` 預編碼為 **25Hz、32 維 `.pt` latent**，並輸出 JSONL manifest（例如 `data/train_manifest.jsonl`）。

### 1. 資料集必要欄位樣式（JSONL / HF Dataset）

| 欄位名稱 | 型別 | 說明與規範 |
| :--- | :--- | :--- |
| `audio` | Audio / Path | 乾淨單人語音；單段長度**嚴禁超過 60 秒**（`max_clip_frames: 1500`），建議切分為 **3～15 秒** 完整語句。 |
| `transcript` | `str` | 日文逐字稿（可含 `[tag]` 與區間標籤）。 |
| `voice_captions` | `list[str]` | 說話者音色描述清單（例如 `["a bright young female voice with clear articulation"]`）。 |
| `style_captions` | `list[str]` | 該句情緒、語氣與語速描述清單（例如 `["speaking cheerfully and naturally"]`）。 |
| `speaker_id` | `str` | 固定填入同一角色 ID（例如 `"vtuber_main"`）。 |

### 2. JSONL 單筆資料範例
```json
{
  "audio": "dataset/wavs/utt_0001.wav",
  "transcript": "こんばんは！今日も配信に来てくれてありがとう。",
  "voice_captions": ["a clear, lively young Japanese female voice"],
  "style_captions": ["cheerful, warm, welcoming tone at a natural pace"],
  "speaker_id": "vtuber_main"
}
```

### 3. 文字正規化鐵律
* `prepare_manifest.py` 預設會呼叫 `irodori_tts/text_normalization.py` 內的 `normalize_text(text, preserve_tags=True)`（執行 Unicode NFKC、統一破折號與長音符 `ー`、清除裝飾符號）。
* 若自行撰寫腳本產生 manifest，**務必手動套用同一正規化函式**，確保訓練與推論分詞一致。

---

## 五、 Speaker Inversion 完整訓練流程

### 1. 環境建置
需要 **Python 3.12+** 與 **`uv`**（支援 `cu128` / `rocm` / `cpu`）：
```bash
git clone https://github.com/Aratako/Irodori-TTS.git
cd Irodori-TTS
uv sync --extra cu128
```

### 2. 訓練起點模型（重要！）
* **唯一合法起點**：全精度標準 RF 基座 **`Aratako/Irodori-TTS-v5-Small`**（`model.safetensors`）。
* **禁止起點**：嚴禁使用 `Irodori-TTS-v5-Small-MF`（MeanFlow 版）或 `Irodori-TTS-v5-Small-Quantized`（量化版）當作訓練起點，否則會直接報錯。

### 3. 官方食譜與核心參數
使用官方設定檔：**`configs/train_v5_small_speaker_inversion.yaml`**

關鍵設定檢查清單：
* `model.use_duration_predictor: true`（**必須與釋出基座一致**，否則會拒絕啟動）。
* **優化器**：固定使用 **AdamW**（不可改為 Muon）。
* **自動內部行為**（不需手動魔改）：
  * 凍結全部 DiT 主幹、Condition Encoders 與 Duration Predictor。
  * 自動開啟 `gradient_checkpointing`（梯度須反傳通過整個凍結 DiT）。
  * 自動關閉所有 condition dropout，讓學習中的向量成為唯一的 speaker source。

### 4. 訓練產出與續訓方式
* **產出檔案**：獨立的聲紋嵌入檔，副檔名為 **`.speaker.safetensors`**（例如 `outputs/v5_speaker_inversion/checkpoint_final.speaker.safetensors`）。
* **續訓雷點**：**不可使用 `--resume`** 續訓 Speaker Inversion；若要接著上次的進度繼續練，請開啟新 run 並傳入：
  ```bash
  --speaker-inversion-init-embedding path/to/checkpoint.speaker.safetensors
  ```

---

## 六、 權重處理與極速部署路徑（4 步 MeanFlow + FP8/INT8）

### 1. 關於「合併權重」的關鍵說明
* **Speaker Inversion 不需要合併權重**：它產出的是獨立的 `.speaker.safetensors` 嵌入向量，推論時直接透過 `--ref-embed` 注入即可，**不需要執行 `convert_checkpoint_to_safetensors.py` 合併，也不需要重跑 MeanFlow 蒸餾**。
* *(對照備忘：只有當你未來改用 **LoRA** 微調時，才需要走 `RF 基座練 LoRA` → `FP32 合併回 RF` → `跑 train_v5_small_meanflow.yaml 蒸餾` → `匯出與量化` 的完整管線。)*

### 2. 將官方 `-MF` 模型量化為 FP8 / INT8（雙重加速）
官方 `Aratako/Irodori-TTS-v5-Small-Quantized` 是基於 40 步 RF 模型；為了直播極速推論，建議用 repo 內的 `quantize_checkpoint.py` 將 **`Aratako/Irodori-TTS-v5-Small-MF`（4 步版）** 自行量化：

* **Ada / Hopper / Blackwell GPU（CC 8.9+）**：選 `float8-weight-only`（音質穩、省頻寬）或 `float8-dynamic`（FP8 Tensor Core 全速）。
* **一般 NVIDIA GPU**：選 `int8-weight-only`（W8A16，官方推薦通用首選）。
* **低顯存 Ampere+ GPU（CC 8.0+）**：選 `int4-weight-only`（僅約 1.2 GB）。

### 3. CLI 快速驗證（`-MF` + `.speaker.safetensors`）
```bash
uv run --no-sync python infer.py \
  --hf-checkpoint Aratako/Irodori-TTS-v5-Small-MF \
  --model-precision bf16 \
  --ref-embed outputs/v5_speaker_inversion/checkpoint_final.speaker.safetensors \
  --style-caption "cheerful, energetic, playful" \
  --text "[soft breathy giggle]そんなこと、誰にも言わないでね。[pause]約束だよ！" \
  --output-wav outputs/test_vtuber.wav
```

### 4. 虛擬人即時串流服務：`Irodori-TTS-Server` 部署設定
1. **`.env` 關鍵設定**：
   * 將 `IRODORI_HF_CHECKPOINT` 指向 `Aratako/Irodori-TTS-v5-Small-MF`（或你本地量化好的 `-MF` 目錄）。
   * **務必刪除或註解 `IRODORI_DEFAULT_NUM_STEPS`**，讓 Runtime 自動讀取 checkpoint metadata 並套用 **4 步**（否則預設的 `40` 會強行覆寫導致延遲暴增）。
2. **角色聲線註冊（`voices.json`）**：
   * 直接在 `voices.json` 中將虛擬人角色綁定至 `checkpoint_final.speaker.safetensors`（或階段 0 預計算好的 30–40 秒 `.pt` latent）。
3. **最低首字延遲（TTFA）串流參數**：
   * API 請求 `POST /v1/audio/speech` 開啟 `stream_format: "sse"`。
   * 調低 `irodori.first_sentence_chunk_min_chars`，讓前端對話 LLM 一吐出首個標點符號（`、` `。` `！` `？`）就立刻生成並播放第一段音訊。

---

## 七、 實作避雷清單（6 大雷點速查）

1. **拿 `-MF` 或量化版當訓練起點**：只接受全精度 `Aratako/Irodori-TTS-v5-Small` RF checkpoint。
2. **對 Speaker Inversion 使用 `--resume`**：必須改用 `--speaker-inversion-init-embedding`。
3. **誤看 `duration_loss` 數值**：Speaker Inversion 模式下 Duration Predictor 完全凍結、無梯度，Log 中的 `duration_loss` 僅供參考；若生成語速偏快或偏慢，推論時直接調整 `--duration-scale`（`> 1.0` 變慢、`< 1.0` 變快）。
4. **對 `-MF` 傳入 `Voice Caption` 或 `CFG` 參數**：`-MF` 蒸餾時已將 CFG 烘焙進權重並關閉 `Voice Caption`，這些參數在推論時會被忽略；情感強弱請完全透過 `Style Caption` 與句內標籤控制。
5. **忘記註解 `.env` 的 `IRODORI_DEFAULT_NUM_STEPS`**：會導致 4 步 `-MF` 被迫跑 40 步。
6. **單段 30 秒長錄音直接當參考音**：請務必使用多段乾淨短句隨機拼接至 30–40 秒，避免音色相似度下降或帶入單一長句的語氣慣性。