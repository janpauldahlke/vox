# vox

Standalone, one-shot local TTS CLI powered by **Qwen3-TTS-12Hz-1.7B** (Apache 2.0, English + German + 8 more languages, zero watermarking).

Designed to be shared cleanly across **flimmerkiste**, **Ivory Tower**, **DSH**, or direct terminal use — no background daemon hogging VRAM.

## 1. Install (isolated Python 3.12 `uv` venv)

```bash
~/dev/vox/setup.sh
```

This creates `~/dev/vox/.venv`, installs `qwen-tts` + `soundfile`, and links `~/.local/bin/vox`.

## 2. Quick Usage

```bash
# Check environment & downloaded models (safe while Gemma-4 is running — zero GPU)
vox check

# List saved voice profiles & built-in speakers
vox voices

# Speak one line with a saved profile (CustomVoice)
vox speak --voice narrator-en --text "One prompt. Four animated views." -o /tmp/test.wav

# Speak in German
vox speak --voice narrator-de --text "Ein Prompt. Vier animierte Ansichten." -o /tmp/test-de.wav
```

## 3. 3-Second Voice Cloning (Your Own Voice!)

Yes, it really is this simple:

1. Download `Qwen/Qwen3-TTS-12Hz-1.7B-Base` into `~/models/Qwen3-TTS-12Hz-1.7B-Base`.
2. Record a clean 5–10 second clip of your voice in a quiet room (no music, no echo) and save it as `~/dev/vox/voices/me.wav`.
3. Create `~/dev/vox/voices/me.json`:
   ```json
   {
     "name": "me",
     "mode": "clone",
     "ref_audio": "me.wav",
     "ref_text": "The exact words you spoke in me.wav.",
     "language": "English"
   }
   ```
4. Test it:
   ```bash
   vox speak --voice me --text "Welcome to Wunderkammer." -o /tmp/me-test.wav
   ```
   Or one-shot without a profile:
   ```bash
   vox clone --ref ~/dev/vox/voices/me.wav --ref-text "Exact words." --text "Welcome to Wunderkammer." -o /tmp/me-test.wav
   ```

## 4. Batch Mode (Used by `flimmerkiste voice`)

```bash
vox batch jobs.json --out-dir ./vo
```

Loads the model once, renders every line into `./vo/<id>.wav`, writes `./vo/manifest.json` with exact durations, and exits (VRAM returns to 0).
