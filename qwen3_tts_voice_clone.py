"""Qwen3-TTS 1.7B Base: clone the user's own voice, narrate Codex script.

Reference recording (33s, user-recorded) is embedded base64 mp3, decoded
in-kernel. ICL clone prompt from ref audio + ref text, then batch-synthesize
the 37 script lines. T4-safe: fp16 + SDPA.
Outputs: /kaggle/working/output.wav/.mp3
"""

import base64
import json
import os
import subprocess
import sys
import time

START = time.monotonic()
MODEL_ID = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
LANGUAGE = "Chinese"
# C variant (user picked 2026-12-24): short 12.8s ref, x-vector only.
REF_TEXT = ("大家好，我是 Dawn。今天给大家分享一个我自己一直在用的小技巧，"
            "操作其实特别简单，跟着我一步一步来就行。先打开设置，找到这个选项，"
            "点进去之后你会发现，之前要折腾半天的事情，现在一分钟就能搞定。"
            "觉得有用的话，记得点个关注，咱们下期见。")
REF_MP3_B64 = "__REF_B64__"
OUT_WAV = "/kaggle/working/output.wav"
OUT_MP3 = "/kaggle/working/output.mp3"
BATCH = 6
PAUSE = 0.28

LINES = [
    "大家好，今天给大家分享一个小技巧。",
    "操作其实特别简单，跟着我一步一步来就行。",
    "觉得有用的话，记得点个关注，咱们下期见。",
]


def log(msg):
    print(f"[{time.monotonic() - START:7.1f}s] {msg}", flush=True)


def ensure_packages():
    try:
        import qwen_tts  # noqa: F401
        import soundfile  # noqa: F401
        log("qwen-tts and soundfile already available.")
        return
    except Exception as e:
        log(f"Installing qwen-tts + soundfile ({type(e).__name__}: {e})")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U",
                    "qwen-tts", "soundfile"], check=True, timeout=1200)
    log("Packages installed.")


def main():
    os.environ.setdefault("HF_HOME", "/tmp/hf")
    os.environ.setdefault("TMPDIR", "/tmp")
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA GPU visible; aborting (no CPU fallback).")
    log(f"GPU: {torch.cuda.get_device_name(0)}, torch={torch.__version__}")
    ensure_packages()

    import numpy as np
    import soundfile as sf
    from qwen_tts import Qwen3TTSModel

    # Decode reference voice.
    ref_mp3 = "/tmp/ref_voice.mp3"
    ref_wav = "/tmp/ref_voice.wav"
    with open(ref_mp3, "wb") as f:
        f.write(base64.b64decode(REF_MP3_B64))
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", ref_mp3,
                    "-ac", "1", "-ar", "24000", ref_wav],
                   check=True, timeout=120)
    info = sf.info(ref_wav)
    log(f"Reference: {info.duration:.1f}s, sr={info.samplerate}")

    model = None
    last_err = None
    for attn in ("sdpa", "eager"):
        try:
            log(f"Loading {MODEL_ID} fp16 attn={attn} ...")
            model = Qwen3TTSModel.from_pretrained(
                MODEL_ID, device_map="cuda:0",
                dtype=torch.float16, attn_implementation=attn)
            log(f"Model loaded with attn={attn}.")
            break
        except Exception as e:  # noqa: BLE001
            last_err = e
            log(f"Load failed attn={attn}: {type(e).__name__}: {e}")
    if model is None:
        raise RuntimeError(f"Model load failed: {last_err!r}")

    prompt = model.create_voice_clone_prompt(
        ref_audio=ref_wav, ref_text=REF_TEXT)
    log("Voice clone prompt created (ICL full reference).")

    wavs = []
    sr = None
    for i in range(0, len(LINES), BATCH):
        chunk = LINES[i:i + BATCH]
        try:
            out, sr = model.generate_voice_clone(
                text=chunk, language=[LANGUAGE] * len(chunk),
                voice_clone_prompt=prompt)
        except Exception as e:  # noqa: BLE001
            log(f"Batch {i // BATCH + 1} failed ({type(e).__name__}: {e}); "
                "retrying line by line.")
            out = []
            for ln in chunk:
                one, sr = model.generate_voice_clone(
                    text=ln, language=LANGUAGE, voice_clone_prompt=prompt)
                out.append(one[0])
        if len(out) != len(chunk):
            raise RuntimeError(f"Expected {len(chunk)} wavs, got {len(out)}")
        wavs.extend(out)
        log(f"Done {min(i + BATCH, len(LINES))}/{len(LINES)} lines.")

    pause = np.zeros(int(sr * PAUSE), dtype=np.float32)
    parts = []
    for idx, w in enumerate(wavs):
        parts.append(np.asarray(w, dtype=np.float32).reshape(-1))
        if idx < len(wavs) - 1:
            parts.append(pause)
    audio = np.concatenate(parts)
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak > 0.98:
        audio = audio * (0.98 / peak)

    os.makedirs(os.path.dirname(OUT_WAV), exist_ok=True)
    sf.write(OUT_WAV, audio, sr, subtype="PCM_16")
    duration = len(audio) / sr
    log(f"Wrote {OUT_WAV}: {duration:.1f}s, {os.path.getsize(OUT_WAV)} bytes")
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", OUT_WAV,
                    "-codec:a", "libmp3lame", "-b:a", "192k", OUT_MP3],
                   check=True, timeout=300)
    log(f"Wrote {OUT_MP3}: {os.path.getsize(OUT_MP3)} bytes")

    with open("/kaggle/working/config_used.json", "w", encoding="utf-8") as f:
        json.dump({"model_id": MODEL_ID, "mode": "voice_clone_icl_full",
                   "ref_seconds": round(info.duration, 2),
                   "lines": len(LINES),
                   "duration_seconds": round(duration, 2),
                   "sample_rate": sr}, f, ensure_ascii=False, indent=2)
    log("DONE")


if __name__ == "__main__":
    main()
