#!/usr/bin/env python3
"""
vox — Standalone local TTS CLI powered by Qwen3-TTS (CustomVoice + 3s Voice Clone).

Designed to be called one-shot by flimmerkiste, Ivory Tower, DSH, or humans:
loads the model, renders WAV(s) + exact durations, and exits (0 VRAM left behind).

Subcommands:
  check                                   Verify runtime & local model directories (zero GPU)
  voices                                  List built-in speakers + saved voice profiles
  speak  --text "..." -o out.wav [...]    Synthesize one line (CustomVoice or profile)
  clone  --ref a.wav --ref-text "..." --text "..." -o out.wav
  batch  jobs.json --out-dir ./vo         Batch render lines + write manifest.json
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path
from typing import Any

VOX_ROOT = Path(__file__).resolve().parent.parent
VOICES_DIR = VOX_ROOT / "voices"
MODELS_DIR = Path.home() / "models"

DEFAULT_CUSTOM_LOCAL = MODELS_DIR / "Qwen3-TTS-12Hz-1.7B-CustomVoice"
DEFAULT_BASE_LOCAL = MODELS_DIR / "Qwen3-TTS-12Hz-1.7B-Base"
DEFAULT_DESIGN_LOCAL = MODELS_DIR / "Qwen3-TTS-12Hz-1.7B-VoiceDesign"

BUILTIN_SPEAKERS = [
    {"speaker": "Ryan", "native": "English", "desc": "Dynamic male voice with strong rhythmic drive"},
    {"speaker": "Aiden", "native": "English", "desc": "Sunny American male voice with a clear midrange"},
    {"speaker": "Uncle_Fu", "native": "Chinese", "desc": "Seasoned male voice with a low, mellow timbre"},
    {"speaker": "Vivian", "native": "Chinese", "desc": "Bright, slightly edgy young female voice"},
    {"speaker": "Serena", "native": "Chinese", "desc": "Warm, gentle young female voice"},
    {"speaker": "Dylan", "native": "Chinese", "desc": "Youthful Beijing male voice, clear timbre"},
    {"speaker": "Eric", "native": "Chinese", "desc": "Lively male voice, slightly husky brightness"},
    {"speaker": "Ono_Anna", "native": "Japanese", "desc": "Playful Japanese female voice"},
    {"speaker": "Sohee", "native": "Korean", "desc": "Warm Korean female voice with rich emotion"},
]


def resolve_model_path(mode: str, override: str | None = None) -> str:
    if override:
        return override
    if mode == "clone":
        env = os.environ.get("VOX_MODEL_BASE")
        if env:
            return env
        return str(DEFAULT_BASE_LOCAL) if DEFAULT_BASE_LOCAL.exists() else "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
    if mode == "design":
        env = os.environ.get("VOX_MODEL_DESIGN")
        if env:
            return env
        return str(DEFAULT_DESIGN_LOCAL) if DEFAULT_DESIGN_LOCAL.exists() else "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign"
    env = os.environ.get("VOX_MODEL_CUSTOM")
    if env:
        return env
    return str(DEFAULT_CUSTOM_LOCAL) if DEFAULT_CUSTOM_LOCAL.exists() else "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"


def load_voice_profile(name_or_path: str | None) -> dict[str, Any]:
    if not name_or_path:
        return {}
    p = Path(name_or_path)
    if not p.exists():
        cand = VOICES_DIR / f"{name_or_path}.json"
        if cand.exists():
            p = cand
        else:
            raise FileNotFoundError(f"Voice profile '{name_or_path}' not found in {VOICES_DIR}")
    profile = json.loads(p.read_text(encoding="utf-8"))
    if profile.get("ref_audio"):
        ref = Path(profile["ref_audio"])
        if not ref.is_absolute() and not ref.exists():
            rel = VOICES_DIR / ref
            if rel.exists():
                profile["ref_audio"] = str(rel)
    return profile


def load_qwen_model(model_id_or_path: str, device: str | None = None):
    import torch
    from qwen_tts import Qwen3TTSModel

    if not device:
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32

    kwargs: dict[str, Any] = {"device_map": device, "dtype": dtype}
    if device.startswith("cuda"):
        has_fa2 = importlib.util.find_spec("flash_attn") is not None
        kwargs["attn_implementation"] = "flash_attention_2" if has_fa2 else "sdpa"

    return Qwen3TTSModel.from_pretrained(model_id_or_path, **kwargs), device


def write_wav(out_path: Path, wav, sr: int) -> float:
    import soundfile as sf

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_path), wav, sr)
    return round(len(wav) / float(sr), 3)


def cmd_check(_args) -> int:
    has_qwen = importlib.util.find_spec("qwen_tts") is not None
    has_sf = importlib.util.find_spec("soundfile") is not None
    has_torch = importlib.util.find_spec("torch") is not None
    has_fa2 = importlib.util.find_spec("flash_attn") is not None

    profiles = sorted(p.stem for p in VOICES_DIR.glob("*.json")) if VOICES_DIR.exists() else []
    res = {
        "ok": has_qwen and has_sf and has_torch,
        "python": sys.executable,
        "packages": {
            "torch": has_torch,
            "qwen_tts": has_qwen,
            "soundfile": has_sf,
            "flash_attn": has_fa2,
        },
        "models": {
            "custom_voice": {"path": str(DEFAULT_CUSTOM_LOCAL), "present": (DEFAULT_CUSTOM_LOCAL / "model.safetensors").exists()},
            "base_clone": {"path": str(DEFAULT_BASE_LOCAL), "present": (DEFAULT_BASE_LOCAL / "model.safetensors").exists()},
            "voice_design": {"path": str(DEFAULT_DESIGN_LOCAL), "present": (DEFAULT_DESIGN_LOCAL / "model.safetensors").exists()},
        },
        "voice_profiles": profiles,
    }
    print(json.dumps(res, indent=2))
    return 0 if res["ok"] else 1


def cmd_voices(_args) -> int:
    profiles = []
    if VOICES_DIR.exists():
        for p in sorted(VOICES_DIR.glob("*.json")):
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                profiles.append({"name": p.stem, "mode": data.get("mode", "custom"), "language": data.get("language", "Auto"), "path": str(p)})
            except Exception:
                continue
    print(json.dumps({"profiles": profiles, "builtin_speakers": BUILTIN_SPEAKERS}, indent=2))
    return 0


def cmd_speak(args) -> int:
    prof = load_voice_profile(args.voice)
    mode = args.mode or prof.get("mode", "custom")
    language = args.language or prof.get("language", "English")
    speaker = args.speaker or prof.get("speaker", "Ryan")
    instruct = args.instruct if args.instruct is not None else prof.get("instruct", "")
    ref_audio = args.ref or prof.get("ref_audio")
    ref_text = args.ref_text if args.ref_text is not None else prof.get("ref_text")

    model_path = resolve_model_path(mode, args.model)
    model, device = load_qwen_model(model_path, args.device)

    if mode == "clone":
        if not ref_audio:
            raise ValueError("mode='clone' requires --ref (or ref_audio in voice profile)")
        wavs, sr = model.generate_voice_clone(
            text=args.text,
            language=language,
            ref_audio=ref_audio,
            ref_text=ref_text or None,
            x_vector_only_mode=not bool(ref_text),
            max_new_tokens=512,
        )
    elif mode == "design":
        wavs, sr = model.generate_voice_design(
            text=args.text,
            language=language,
            instruct=instruct,
            max_new_tokens=512,
        )
    else:
        wavs, sr = model.generate_custom_voice(
            text=args.text,
            language=language,
            speaker=speaker,
            instruct=instruct or "",
            max_new_tokens=512,
        )

    out_path = Path(args.out)
    dur = write_wav(out_path, wavs[0], sr)
    print(json.dumps({
        "ok": True,
        "mode": mode,
        "device": device,
        "model": model_path,
        "out": str(out_path),
        "sample_rate": sr,
        "duration_sec": dur,
    }, indent=2))
    return 0


def cmd_batch(args) -> int:
    spec = json.loads(Path(args.jobs).read_text(encoding="utf-8"))
    prof = load_voice_profile(args.voice or spec.get("voice"))

    mode = args.mode or spec.get("mode") or prof.get("mode", "custom")
    default_lang = args.language or spec.get("language") or prof.get("language", "English")
    default_speaker = args.speaker or spec.get("speaker") or prof.get("speaker", "Ryan")
    default_instruct = args.instruct if args.instruct is not None else (spec.get("instruct") or prof.get("instruct", ""))
    ref_audio = args.ref or spec.get("ref_audio") or prof.get("ref_audio")
    ref_text = args.ref_text if args.ref_text is not None else (spec.get("ref_text") or prof.get("ref_text"))

    items = spec.get("items") or []
    if not items:
        print(json.dumps({"ok": False, "error": "jobs file has 0 items"}))
        return 1

    model_path = resolve_model_path(mode, args.model or spec.get("model"))
    model, device = load_qwen_model(model_path, args.device)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    clone_prompt = None
    if mode == "clone":
        if not ref_audio:
            raise ValueError("Batch mode='clone' requires ref_audio (in profile, jobs.json, or --ref)")
        clone_prompt = model.create_voice_clone_prompt(
            ref_audio=ref_audio,
            ref_text=ref_text or None,
            x_vector_only_mode=not bool(ref_text),
        )

    results = []
    for idx, item in enumerate(items, start=1):
        item_id = item.get("id") or f"vo_{idx:02d}"
        text = (item.get("text") or "").strip()
        if not text:
            continue
        lang = item.get("language") or default_lang
        spk = item.get("speaker") or default_speaker
        inst = item.get("instruct") if item.get("instruct") is not None else default_instruct
        wav_path = out_dir / f"{item_id}.wav"

        if mode == "clone":
            wavs, sr = model.generate_voice_clone(
                text=text,
                language=lang,
                voice_clone_prompt=clone_prompt,
                max_new_tokens=512,
            )
        elif mode == "design":
            wavs, sr = model.generate_voice_design(
                text=text,
                language=lang,
                instruct=inst,
                max_new_tokens=512,
            )
        else:
            wavs, sr = model.generate_custom_voice(
                text=text,
                language=lang,
                speaker=spk,
                instruct=inst or "",
                max_new_tokens=512,
            )

        dur = write_wav(wav_path, wavs[0], sr)
        results.append({
            "id": item_id,
            "clip_id": item.get("clip_id"),
            "text": text,
            "wav": str(wav_path.resolve()),
            "sample_rate": sr,
            "duration_sec": dur,
        })

    manifest = {
        "ok": True,
        "schema": "vox.manifest.v1",
        "mode": mode,
        "device": device,
        "model": model_path,
        "count": len(results),
        "total_duration_sec": round(sum(r["duration_sec"] for r in results), 3),
        "items": results,
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({"ok": True, "manifest": str(manifest_path), "count": len(results), "total_duration_sec": manifest["total_duration_sec"]}, indent=2))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(prog="vox", description="Standalone local Qwen3-TTS CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("check", help="Check packages, local models, and voice profiles (zero GPU)")
    sub.add_parser("voices", help="List saved voice profiles and built-in speakers")

    p_sp = sub.add_parser("speak", help="Synthesize a single line")
    p_sp.add_argument("--text", required=True)
    p_sp.add_argument("-o", "--out", required=True)
    p_sp.add_argument("--voice", default=None, help="Voice profile name or JSON path")
    p_sp.add_argument("--mode", choices=["custom", "clone", "design"], default=None)
    p_sp.add_argument("--speaker", default=None)
    p_sp.add_argument("--language", default=None)
    p_sp.add_argument("--instruct", default=None)
    p_sp.add_argument("--ref", default=None, help="Reference WAV for clone mode")
    p_sp.add_argument("--ref-text", default=None, help="Exact transcript of reference WAV")
    p_sp.add_argument("--model", default=None, help="Override model path or HF repo id")
    p_sp.add_argument("--device", default=None, help="cuda:0 or cpu")

    p_cl = sub.add_parser("clone", help="Shortcut for 3-second voice cloning (uses Base model)")
    p_cl.add_argument("--ref", required=True, help="Reference WAV (3–15s clean speech)")
    p_cl.add_argument("--ref-text", default="", help="Exact transcript of reference WAV (recommended)")
    p_cl.add_argument("--text", required=True)
    p_cl.add_argument("-o", "--out", required=True)
    p_cl.add_argument("--language", default="English")
    p_cl.add_argument("--model", default=None)
    p_cl.add_argument("--device", default=None)

    p_ba = sub.add_parser("batch", help="Batch synthesize lines from a JSON job file")
    p_ba.add_argument("jobs", help="Path to jobs JSON")
    p_ba.add_argument("--out-dir", required=True, help="Output directory for WAVs + manifest.json")
    p_ba.add_argument("--voice", default=None)
    p_ba.add_argument("--mode", choices=["custom", "clone", "design"], default=None)
    p_ba.add_argument("--speaker", default=None)
    p_ba.add_argument("--language", default=None)
    p_ba.add_argument("--instruct", default=None)
    p_ba.add_argument("--ref", default=None)
    p_ba.add_argument("--ref-text", default=None)
    p_ba.add_argument("--model", default=None)
    p_ba.add_argument("--device", default=None)

    args = ap.parse_args()
    if args.cmd == "check":
        return cmd_check(args)
    if args.cmd == "voices":
        return cmd_voices(args)
    if args.cmd == "speak":
        return cmd_speak(args)
    if args.cmd == "clone":
        args.voice = None
        args.mode = "clone"
        args.speaker = None
        args.instruct = None
        return cmd_speak(args)
    if args.cmd == "batch":
        return cmd_batch(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
