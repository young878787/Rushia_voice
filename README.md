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

## 情緒與語氣標籤手冊

出處是官方文件，全文與更多範例看 `third_party/Irodori-TTS/docs/`：[inference.md](third_party/Irodori-TTS/docs/inference.md#tags)（規則）、[tag_examples.md](third_party/Irodori-TTS/docs/tag_examples.md)（約 100 句完整範例）、[tags.csv](third_party/Irodori-TTS/docs/tags.csv)（常用描述與頻率分級，tier 1 最常見、最可靠）。

### 三種控制方式

| 方式 | 寫在哪 | 作用 |
| :--- | :--- | :--- |
| 語氣標籤 `[...]`（delivery） | 文字內，句首或語氣改變處 | 描述後面的說法：情緒、方式、音質。沒有結尾標籤，作用到下一個語氣標籤 |
| 事件標籤 `[...]`（event） | 文字內，聲音出現的位置 | 呼吸、笑、嘆氣、倒抽氣、停頓等無詞的聲音 |
| 範圍標籤 `<名稱>…</名稱>` | 文字內，包住要作用的字 | 7 個固定標籤，見下表 |
| Style caption | `--style-caption`／請求的 `irodori.style_caption` | 整段的表演風格描述（日文或英文皆可），與標籤搭配效果最好 |

| 範圍標籤 | 效果 | 常用範圍 |
| :--- | :--- | :--- |
| `<soft>` | 輕柔安靜 | 整句或整段（訓練資料中最常見） |
| `<whisper>` | 耳語 | 整句、整段或一個片語 |
| `<slow>` / `<fast>` | 慢而拖長／快速；會改變預測的長度 | 一個字詞～整句 |
| `<forceful>` | 有力、大聲 | 一個子句或一句 |
| `<emphasis>` | 強調一個字或短語 | 一個字或短語 |
| `<stress>` | 重音（最少見，最不穩定；要強調優先用 `<emphasis>`） | 一個字 |

### 寫法要點

- **沒有標籤的文字會偏平**，即使有 Style caption 也一樣。要有情緒，至少在句首放一個語氣標籤；中性朗讀用純文字或 `[calm, measured narration]`。
- 標籤**用英文小寫**，一個標籤 1~3 個描述、用逗號組合（`[shy, breathy, hesitant]`）；事件可加形容詞改變聲音（`[gasp]`、`[sharp gasp]`、`[shaky gasp]` 是不同聲音）。其他語言的標籤不保證有效。
- 事件標籤放在句首、句尾，或 `、`、`…`、`。` 之後，不要放在字中間。兩種標籤可相鄰：`[soft exhale][weary, breathy]もう、いいよ。`
- 範圍標籤要**成對**，可以巢狀（`<soft><slow>…</slow></soft>`），裡面也能放 `[...]`。
- 文字本身拼出來的聲音（`はぁ`、`ふふっ`）會照字唸；`[breathy sigh]`、`[soft breathy giggle]` 才是不含字的聲音。
- 數量：約 10 秒的一句，旁白或閒聊 1~2 個標籤，角色演出 3~4 個。

### 範例

以下都取自官方 `tag_examples.md`／`inference.md`：

| 用途 | 文字 |
| :--- | :--- |
| 單一語氣標籤 | `[calm, matter-of-fact]明日の会議は、十時からに変更になりました。` |
| 語氣 + 句間換氣 | `[gentle, reassuring]大丈夫だよ。[soft inhalation]ゆっくりでいいから、話してみて。` |
| `<soft>` 包整句，內含語氣與嘆氣 | `<soft>[tender, breathy]おかえりなさい。[soft breathy sigh]今日も一日、お疲れさま。</soft>` |
| 語氣 + 強調一個詞 | `[cheerful and enthusiastic]見て見て、<emphasis>ついに</emphasis>完成したんだよ!` |
| 先笑聲、再語氣 | `[soft breathy giggle][playful, teasing]もう、また寝坊したの?` |
| 句中事件、再換語氣 | `[calm, composed]大丈夫、落ち着いて。[sharp gasp][startled, breathy]……待って、今の音、なに?` |
| 耳語 | `<whisper>ここだけの話なんだけど、</whisper>[playful, teasing]実はもう知ってたんだ。` |
| 慢 / 快 | `[drawn-out, realizing]<slow>へえ、そうなんだ。</slow>[quick gasp]<fast>あ、いけない、もう行かなきゃ。</fast>` |
| 巢狀範圍標籤 | `[alarmed, urgent shouting]<forceful><fast>早く逃げて!</fast></forceful>` |

Style caption 範例（官方的日文寫法）：`明るく親しみやすい、快活な話し方。弾むようなリズムで抑揚を豊かに使い、最後は丁寧に結ぶ。` 可以只給 caption，也可以和標籤一起用（caption 定整體表演，標籤定發生的位置）。

### 用法

離線（在 `third_party/Irodori-TTS`）：

```bash
uv run --no-sync python infer.py \
  --checkpoint ../../AI_models/Irodori-TTS-v5-Small-MF/model.safetensors \
  --codec-repo ../../AI_models/Semantic-DACVAE-Japanese-32dim/weights.pth \
  --model-precision bf16 \
  --ref-embed ../../voices/rushia.step1250.speaker.safetensors \
  --text '[soft breathy giggle][playful, teasing]もう、また寝坊したの?' \
  --style-caption "明るく親しみやすい、快活な話し方。" \
  --output-wav ../../outputs/tag_demo.wav
```

伺服器：標籤寫在 `input`，Style caption 放 `irodori.style_caption`：

```bash
curl http://127.0.0.1:8088/v1/audio/speech -H "Content-Type: application/json" -d '{
  "model": "irodori-tts", "voice": "rushia", "response_format": "wav",
  "input": "[soft breathy giggle][playful, teasing]もう、また寝坊したの?",
  "irodori": {"style_caption": "明るく親しみやすい、快活な話し方。"}
}' --output out.wav
```

### 使用 MF 模型的注意

- **不支援 Voice caption**，CFG 已在蒸餾時烘焙進權重，`--cfg-scale-*` 無效，所以**不能靠調 CFG 加強標籤或 caption 的效果**；情緒強弱靠 Style caption 與標籤本身。
- **伺服器切句會讓語氣標籤中斷。** 每個區塊獨立合成：被切開的範圍標籤會自動在每塊補上，但句首的 `[...]` 語氣標籤只留在第一塊。實測 `<soft>[tender, breathy]おかえりなさい。[soft breathy sigh]今日も一日、お疲れさま。ゆっくり休んでね。</soft>` 在 `chunk_min_chars=1` 時被切成 4 塊，只有第 1 塊有 `[tender, breathy]`。對策：長文在每句開頭重複語氣標籤，或請求加 `"chunking_enabled": false`（官方說明單次生成最長約 60 秒）。
- 以上 9 個範例與 2 個 Style caption 用法，都已用本專案聲線在伺服器上實際合成；ASR 轉錄確認標籤**沒有被唸出來**（轉錄內容皆為日文原句、不含英文）。`<slow>`/`<fast>` 有改變長度（例：慢快範例 4.60 秒 vs 去標籤 4.84 秒；`<forceful><fast>` 範例 1.64 秒 vs 2.00 秒）。**情緒與語氣是否到位未做人工聽測**，標籤強度要靠耳朵調整。

## 部署

用 [Aratako/Irodori-TTS-Server](https://github.com/Aratako/Irodori-TTS-Server)（OpenAI 相容，MIT）。**共用 `third_party/Irodori-TTS/.venv`**，不另建 venv：

```bash
# 一次性
git clone https://github.com/Aratako/Irodori-TTS-Server.git third_party/Irodori-TTS-Server
cd third_party/Irodori-TTS && uv pip install --python .venv/Scripts/python.exe "pydantic-settings>=2.6.0" "python-dotenv>=1.0.1"
# 啟動（在伺服器資料夾執行，它從那裡讀 .env）
cd ../Irodori-TTS-Server && PYTHONPATH="src;../Irodori-TTS" ../Irodori-TTS/.venv/Scripts/python.exe -m irodori_openai_tts
```

- 共用 venv 只新增 `pydantic-settings`、`python-dotenv` 兩個套件，其餘（fastapi、uvicorn、torch 2.10.0+cu128 等）原本就有；移除用 `uv pip uninstall`。
- 不用 `uv sync`／`pip install` 伺服器本身：它的相依會從 GitHub 裝最新的 `irodori-tts`，改用 `PYTHONPATH` 指向本機 `third_party/Irodori-TTS`，伺服器與離線推論因此是同一份程式。
- `third_party/Irodori-TTS-Server/.env`（不進 git）：

  ```env
  IRODORI_HOST=127.0.0.1
  IRODORI_PORT=8088
  IRODORI_CHECKPOINT=D:/Rushia_voice/AI_models/Irodori-TTS-v5-Small-MF/model.safetensors
  IRODORI_CODEC_REPO=D:/Rushia_voice/AI_models/Semantic-DACVAE-Japanese-32dim/weights.pth
  IRODORI_MODEL_DEVICE=cuda
  IRODORI_CODEC_DEVICE=cuda
  IRODORI_MODEL_PRECISION=bf16
  IRODORI_PRELOAD=true
  IRODORI_VOICES_DIR=D:/Rushia_voice/voices
  IRODORI_DEFAULT_VOICE=rushia
  IRODORI_ALLOW_NO_REF_VOICE=false
  # 不設 IRODORI_DEFAULT_NUM_STEPS，MF 預設 4 步（設 40 會讓 MF 跑 40 步）
  # 不設 IRODORI_DEFAULT_FIRST_SENTENCE_CHUNK_MIN_CHARS：第一句不在第一個標點切（定案，見下方取捨）
  ```

- 聲線別名在 [voices/voices.json](voices/voices.json)：`rushia` → `rushia.step1250.speaker.safetensors`。
- 串流：`POST /v1/audio/speech`，帶 `"stream_format": "sse"`，每個切好的文字區塊送一個 `audio_chunk` 事件（內含 base64 wav），最後送 `done`。

驗收用 `python scripts/test_server.py --compare-dir outputs/bench/mf4_bf16`（stdlib，需先啟動伺服器）。實測（RTX 5060 Ti，本機迴路，不含網路與 LLM）：

| 項目 | 結果 |
| :--- | :--- |
| 載入／顯存 | 約 20 秒；伺服器約佔 5.5 GB |
| 與離線輸出 | 關閉切句（`chunking_enabled: false`）後 5 句逐樣本完全相同 |
| SSE 首包延遲（長文 112 字，中位數） | 0.70 秒（定案設定：不切第一句）；若設 `first_sentence_chunk_min_chars=1` 為 0.54 秒。兩者皆低於 1.5 秒 |
| 播放斷點 | 0（每個區塊都在前一塊播完前抵達） |

**定案：第一句不切。** `first_sentence_chunk_min_chars=1`（計畫書 §六.4 的建議值）只快約 0.1~0.2 秒，代價是第一塊只剩「こんばんは！」約 1.6 秒，各塊獨立合成、語氣可能不連貫，輸出也和整句一次生成不同。需要時可在單次請求用 `irodori.first_sentence_chunk_min_chars` 覆寫。

## 致謝

- [Aratako](https://github.com/Aratako)：Irodori-TTS 與上述 v5 系列模型、Semantic-DACVAE 權重。
- [taresh18](https://github.com/taresh18)：[TTSizer](https://github.com/taresh18/TTSizer) 原作者（本專案使用其 fork：[young878787/TTSizer](https://github.com/young878787/TTSizer)）。
- Irodori-TTS 所參考／使用的研究與工具：[Echo-TTS](https://jordandarefsky.com/blog/2025/echo/)、[dots.tts](https://github.com/studio-dots-ai/dots.tts)、[DACVAE](https://github.com/facebookresearch/dacvae)、[SilentCipher](https://github.com/sony/silentcipher)。
- 感謝所有為開源 TTS 社群貢獻的作者。
