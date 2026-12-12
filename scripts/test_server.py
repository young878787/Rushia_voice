"""Irodori-TTS-Server 驗收：健康檢查、聲線註冊、非串流、與離線輸出比對、SSE 串流與首包延遲。只用標準函式庫。

先啟動伺服器（見 README「部署」），再執行：
  python scripts/test_server.py --compare-dir outputs/bench/mf4_bf16

首包延遲 = 送出請求到收完第一個 audio_chunk 事件的時間（含連線、切句、合成、base64），暖機 1 次後取中位數。
超過 --threshold 秒則結束碼為 1。
"""

from __future__ import annotations

import argparse
import array
import base64
import http.client
import io
import json
import statistics
import sys
import time
import wave
from pathlib import Path
from urllib.parse import urlparse

from common import REPO_ROOT, rel_posix

TIMEOUT = 120


def connect(base: str) -> http.client.HTTPConnection:
    u = urlparse(base)
    return http.client.HTTPConnection(u.hostname, u.port, timeout=TIMEOUT)


def get_json(base: str, path: str) -> dict:
    conn = connect(base)
    try:
        conn.request("GET", path)
        resp = conn.getresponse()
        body = resp.read()
        if resp.status != 200:
            raise SystemExit(f"❌ GET {path} → {resp.status}: {body[:200]!r}")
        return json.loads(body)
    finally:
        conn.close()


def speech_payload(
    text: str, voice: str, seed: int, sse: bool, chunk_min_chars: int | None, first_min_chars: int | None = None
) -> bytes:
    irodori: dict = {"seed": seed}
    if chunk_min_chars is not None:
        irodori.update({"chunking_enabled": True, "chunk_min_chars": chunk_min_chars})
    if first_min_chars is not None:
        irodori["first_sentence_chunk_min_chars"] = first_min_chars
    body: dict = {"model": "irodori-tts", "input": text, "voice": voice, "response_format": "wav", "irodori": irodori}
    if sse:
        body["stream_format"] = "sse"
    return json.dumps(body, ensure_ascii=False).encode("utf-8")


def post_speech(base: str, payload: bytes, accept: str) -> tuple[http.client.HTTPConnection, http.client.HTTPResponse]:
    conn = connect(base)
    conn.request("POST", "/v1/audio/speech", body=payload, headers={"Content-Type": "application/json", "Accept": accept})
    return conn, conn.getresponse()


def wav_info(data: bytes) -> tuple[tuple[int, int, int], bytes]:
    with wave.open(io.BytesIO(data)) as w:
        return (w.getnchannels(), w.getsampwidth(), w.getframerate()), w.readframes(w.getnframes())


def seconds(params: tuple[int, int, int], frames: bytes) -> float:
    ch, width, rate = params
    return len(frames) / (ch * width * rate)


def synth_once(base: str, text: str, voice: str, seed: int) -> tuple[float, bytes]:
    t0 = time.perf_counter()
    conn, resp = post_speech(base, speech_payload(text, voice, seed, False, None), "audio/wav")
    try:
        data = resp.read()
        if resp.status != 200:
            raise SystemExit(f"❌ POST /v1/audio/speech → {resp.status}: {data[:300]!r}")
        return time.perf_counter() - t0, data
    finally:
        conn.close()


def stream_once(base: str, text: str, voice: str, seed: int, chunk_min_chars: int, first_min_chars: int | None) -> dict:
    t0 = time.perf_counter()
    payload = speech_payload(text, voice, seed, True, chunk_min_chars, first_min_chars)
    conn, resp = post_speech(base, payload, "text/event-stream")
    try:
        if resp.status != 200:
            raise SystemExit(f"❌ SSE → {resp.status}: {resp.read()[:300]!r}")
        headers_s = time.perf_counter() - t0
        chunks: list[dict] = []
        done: dict | None = None
        event = ""
        while True:
            raw = resp.readline()
            if not raw:
                break
            line = raw.decode("utf-8").rstrip("\r\n")
            if line.startswith("event:"):
                event = line[6:].strip()
            elif line.startswith("data:"):
                payload = json.loads(line[5:].strip())
                if event == "audio_chunk":
                    params, frames = wav_info(base64.b64decode(payload["audio_base64"]))
                    chunks.append(
                        {"index": payload["index"], "text": payload["text"], "arrive_s": time.perf_counter() - t0,
                         "audio_s": seconds(params, frames), "params": params, "frames": frames}
                    )
                elif event == "done":
                    done = payload
        return {"headers_s": headers_s, "chunks": chunks, "done": done, "total_s": time.perf_counter() - t0}
    finally:
        conn.close()


def pcm_diff(a: bytes, b: bytes) -> tuple[int, int]:
    """回傳 (長度差的樣本數, 共同長度內的最大絕對差)；皆為 16-bit PCM。"""
    xa, xb = array.array("h"), array.array("h")
    xa.frombytes(a)
    xb.frombytes(b)
    n = min(len(xa), len(xb))
    return len(xa) - len(xb), max((abs(xa[i] - xb[i]) for i in range(n)), default=0)


def check_stream_format(result: dict) -> list[str]:
    problems = []
    chunks, done = result["chunks"], result["done"]
    if not chunks:
        problems.append("沒有收到任何 audio_chunk")
    if [c["index"] for c in chunks] != list(range(len(chunks))):
        problems.append(f"index 不連續：{[c['index'] for c in chunks]}")
    if done is None or done.get("chunks") != len(chunks):
        problems.append(f"done 事件不符：{done}，實際區塊數 {len(chunks)}")
    if len({c["params"] for c in chunks}) > 1:
        problems.append("各區塊的 wav 參數不一致")
    return problems


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base", default="http://127.0.0.1:8088")
    p.add_argument("--voice", default="rushia")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--runs", type=int, default=5, help="串流計時次數（另有 1 次暖機）")
    p.add_argument("--threshold", type=float, default=1.5, help="首包延遲上限（秒）")
    p.add_argument("--chunk-min-chars", type=int, default=30, help="第二句起的切句門檻（第一句由伺服器設定）")
    p.add_argument("--first-min-chars", type=int, help="覆寫第一句的切句門檻；不給則用伺服器設定")
    p.add_argument("--compare-dir", type=Path, help="離線輸出資料夾（s1.wav…s5.wav），逐樣本比對")
    p.add_argument("--sentences", type=Path, default=REPO_ROOT / "data" / "eval" / "test_sentences.txt")
    p.add_argument("--long-text", type=Path, default=REPO_ROOT / "data" / "eval" / "long_text.txt")
    p.add_argument("--out-dir", type=Path, default=REPO_ROOT / "outputs" / "server_check")
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    failed = False

    health = get_json(args.base, "/health")
    print(f"健康檢查：{health['status']}，checkpoint={health['runtime']['checkpoint']}，"
          f"{health['model']['model_precision']}，loaded={health['runtime']['loaded']}")
    voices = get_json(args.base, "/v1/audio/voices")
    ids = [v.get("id") or v.get("voice_id") for v in voices.get("data", voices.get("voices", []))]
    print(f"聲線：{ids}")
    if args.voice not in ids:
        print(f"❌ 聲線 {args.voice!r} 未註冊")
        return 1

    sentences = args.sentences.read_text(encoding="utf-8").splitlines()
    synth_once(args.base, sentences[0], args.voice, args.seed)  # 暖機
    print("\n非串流（seed 固定）：")
    for i, text in enumerate(sentences, 1):
        elapsed, data = synth_once(args.base, text, args.voice, args.seed)
        out = args.out_dir / f"s{i}.wav"
        out.write_bytes(data)
        params, frames = wav_info(data)
        line = f"  s{i}: {elapsed:.2f}s 回應，音訊 {seconds(params, frames):.2f}s，{params[2]}Hz"
        if args.compare_dir is not None:
            ref_params, ref_frames = wav_info((args.compare_dir / f"s{i}.wav").read_bytes())
            length_diff, max_diff = pcm_diff(frames, ref_frames)
            same = frames == ref_frames
            line += f"｜離線比對：{'逐樣本完全相同' if same else f'長度差 {length_diff} 樣本、最大差 {max_diff}/32767'}"
            if ref_params != params:
                line += f"（參數不同：{params} vs {ref_params}）"
        print(line)

    long_text = args.long_text.read_text(encoding="utf-8").strip()
    print(f"\nSSE 串流（長文 {len(long_text)} 字，第二句起 chunk_min_chars={args.chunk_min_chars}）：")
    stream_once(args.base, long_text, args.voice, args.seed, args.chunk_min_chars, args.first_min_chars)  # 暖機
    firsts, results = [], []
    for _ in range(args.runs):
        r = stream_once(args.base, long_text, args.voice, args.seed, args.chunk_min_chars, args.first_min_chars)
        problems = check_stream_format(r)
        if problems:
            print("  ❌ 格式問題：" + "；".join(problems))
            failed = True
        results.append(r)
        firsts.append(r["chunks"][0]["arrive_s"] if r["chunks"] else float("inf"))
    last = results[-1]
    print(f"  首包延遲（{args.runs} 次）：{', '.join(f'{x:.3f}' for x in firsts)} 秒，中位數 {statistics.median(firsts):.3f} 秒")
    print(f"  回應標頭 {last['headers_s']:.3f}s，全部完成 {last['total_s']:.2f}s，音訊總長 {sum(c['audio_s'] for c in last['chunks']):.2f}s")
    played = 0.0
    underruns = 0
    for c in last["chunks"]:
        gap = c["arrive_s"] - (last["chunks"][0]["arrive_s"] + played)
        status = "來得及" if gap <= 0 else f"晚 {gap:.2f}s（播放會斷）"
        underruns += gap > 0
        print(f"  chunk {c['index']}: 到達 {c['arrive_s']:.3f}s，長 {c['audio_s']:.2f}s，{status}｜{c['text'][:24]}")
        played += c["audio_s"]
    params = last["chunks"][0]["params"]
    joined = args.out_dir / "stream_joined.wav"
    with wave.open(str(joined), "wb") as w:
        w.setnchannels(params[0])
        w.setsampwidth(params[1])
        w.setframerate(params[2])
        w.writeframes(b"".join(c["frames"] for c in last["chunks"]))
    print(f"  串接輸出 → {rel_posix(joined)}；播放斷點 {underruns} 處")

    median = statistics.median(firsts)
    verdict = "通過" if median <= args.threshold else "未通過"
    print(f"\n首包延遲 {median:.3f}s vs 上限 {args.threshold}s → {verdict}")
    return 1 if failed or median > args.threshold else 0


if __name__ == "__main__":
    sys.exit(main())
