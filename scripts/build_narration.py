"""Synthesize pre-rendered Kokoro-82M narration tracks, WebVTT captions, and synced timeline manifest.

Uses:
- `hexgrad/Kokoro-82M` (`KModel` + `KPipeline(lang_code="a", device="cpu")`)
- Voice `af_heart`, speed `0.88`, 24 kHz mono PCM WAV masters (`outputs/audio_masters/`)
- macOS native `/usr/bin/afconvert` for 64 kbps mono AAC `.m4a` delivery tracks (`space/audio/`)
- Word-level timestamps (`MToken.start_ts` / `end_ts`) with word-anchored cue resolution
"""

from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCRIPT_PATH = PROJECT_ROOT / "narration" / "script.yaml"
WAV_MASTER_DIR = PROJECT_ROOT / "outputs" / "audio_masters"
SPACE_AUDIO_DIR = PROJECT_ROOT / "space" / "audio"
SPACE_CAPTIONS_DIR = PROJECT_ROOT / "space" / "captions"
MANIFEST_PATH = PROJECT_ROOT / "space" / "data" / "narration_manifest.json"

_PUNCT_ONLY_RE = re.compile(r"^[\.,!?;:\u2014\u2013\-'\")\]\}]+$")
_NORM_TOKEN_RE = re.compile(r"[^a-z0-9]+")


def _norm_word(text: str) -> str:
    return _NORM_TOKEN_RE.sub("", text.lower())


def _normalize_loudness(wav: np.ndarray, target_dbfs: float = -16.0, peak_limit_dbfs: float = -1.5) -> np.ndarray:
    """Normalize speech loudness using active-speech RMS targeting -16 dBFS with peak protection."""
    arr = wav.astype(np.float32, copy=True)
    # Measure RMS over active speech samples (> -45 dBFS) so pauses don't skew loudness
    active = arr[np.abs(arr) > 0.0056]
    if active.size == 0:
        return arr
    rms = float(np.sqrt(np.mean(active**2)))
    if rms <= 1e-8:
        return arr
    target_linear = 10.0 ** (target_dbfs / 20.0)
    gain = target_linear / rms
    arr *= gain

    peak = float(np.max(np.abs(arr)))
    peak_limit = 10.0 ** (peak_limit_dbfs / 20.0)
    if peak > peak_limit:
        arr *= peak_limit / peak
    return np.clip(arr, -0.99, 0.99)


def _detect_leading_silence_s(wav: np.ndarray, sample_rate: int, threshold: float = 0.008) -> float:
    idx = np.flatnonzero(np.abs(wav) > threshold)
    if idx.size == 0:
        return 0.0
    return float(idx[0]) / float(sample_rate)


def _encode_aac_m4a(wav_path: Path, m4a_path: Path, bitrate: int = 64000) -> float:
    """Encode 24 kHz mono WAV to AAC .m4a using macOS native afconvert and return exact duration."""
    m4a_path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "/usr/bin/afconvert",
            "-f",
            "m4af",
            "-d",
            "aac",
            "-b",
            str(bitrate),
            "-c",
            "1",
            str(wav_path),
            str(m4a_path),
        ],
        check=True,
    )
    info = subprocess.check_output(["/usr/bin/afinfo", str(m4a_path)], text=True)
    for line in info.splitlines():
        if "estimated duration:" in line:
            match = re.search(r"estimated duration:\s*([0-9.]+)\s*sec", line)
            if match:
                return float(match.group(1))
    raise RuntimeError(f"Could not parse duration from afinfo for {m4a_path}")


def _format_vtt_ts(seconds: float) -> str:
    ms_total = max(0, int(round(seconds * 1000)))
    hours, rem = divmod(ms_total, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}.{ms:03d}"


def _write_vtt(beats: list[dict[str, Any]], vtt_path: Path) -> None:
    lines = ["WEBVTT", ""]
    for idx, beat in enumerate(beats, start=1):
        lines.append(str(idx))
        lines.append(f"{_format_vtt_ts(beat['start_s'])} --> {_format_vtt_ts(beat['end_s'])}")
        lines.append(beat["text"].strip())
        lines.append("")
    vtt_path.parent.mkdir(parents=True, exist_ok=True)
    vtt_path.write_text("\n".join(lines), encoding="utf-8")


def _resolve_anchor_time(
    anchor: str,
    beat_words: list[dict[str, Any]],
    search_from_idx: int,
    chapter_id: str,
    beat_id: str,
) -> tuple[float, int]:
    """Find the start timestamp of `anchor` phrase within `beat_words`."""
    needle = [_norm_word(w) for w in anchor.split() if _norm_word(w)]
    if not needle:
        raise ValueError(f"Empty cue anchor in {chapter_id}/{beat_id}")

    hay = [_norm_word(w["w"]) for w in beat_words]
    n = len(needle)

    # Search forward from previous cue position first, then full beat as fallback
    for start_scan in (search_from_idx, 0):
        for i in range(start_scan, len(hay) - n + 1):
            if hay[i : i + n] == needle:
                return float(beat_words[i]["s"]), i + 1

    # Substring fallback for hyphenated words (e.g. "twenty-six" vs "twenty six")
    joined_needle = "".join(needle)
    for i in range(len(hay)):
        acc = ""
        for j in range(i, min(len(hay), i + n + 3)):
            acc += hay[j]
            if joined_needle in acc:
                return float(beat_words[i]["s"]), i + 1

    raise ValueError(
        f"Cue anchor {anchor!r} not found in {chapter_id}/{beat_id}. "
        f"Available tokens: {[w['w'] for w in beat_words]}"
    )


def _validate_stage_block(stage_raw: dict[str, Any] | None, chapter_id: str, beat_id: str) -> dict[str, Any]:
    if not stage_raw or not stage_raw.get("headline"):
        raise ValueError(f"Missing stage.headline in {chapter_id}/{beat_id}")
    headline = " ".join(str(stage_raw["headline"]).split())
    subline = " ".join(str(stage_raw.get("subline", "")).split())
    h_words = len(headline.split())
    s_words = len(subline.split()) if subline else 0
    if h_words > 8:
        raise ValueError(f"{chapter_id}/{beat_id} stage.headline exceeds 8 words ({h_words}): {headline!r}")
    if s_words > 12:
        raise ValueError(f"{chapter_id}/{beat_id} stage.subline exceeds 12 words ({s_words}): {subline!r}")
    out: dict[str, Any] = {"headline": headline}
    if subline:
        out["subline"] = subline
    if stage_raw.get("metric") is not None:
        out["metric"] = str(stage_raw["metric"])
    return out


def sync_stage_metadata(script_path: Path = SCRIPT_PATH, manifest_path: Path = MANIFEST_PATH) -> Path:
    """Inject validated `stage:` blocks from script.yaml into existing narration_manifest.json."""
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found at {manifest_path}; run full build first.")
    spec = yaml.safe_load(script_path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    stage_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    for ch in spec["chapters"]:
        for beat in ch["beats"]:
            stage_by_key[(ch["id"], beat["id"])] = _validate_stage_block(
                beat.get("stage"), ch["id"], beat["id"]
            )

    for ch in manifest["chapters"]:
        for beat in ch["beats"]:
            key = (ch["id"], beat["id"])
            if key not in stage_by_key:
                raise KeyError(f"Beat {key} missing from {script_path}")
            beat["stage"] = stage_by_key[key]

    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Synced {len(stage_by_key)} stage blocks into {manifest_path} (audio & timings untouched).")
    return manifest_path


def build_all_narration(script_path: Path = SCRIPT_PATH) -> Path:
    from kokoro import KModel, KPipeline

    spec = yaml.safe_load(script_path.read_text(encoding="utf-8"))
    meta = spec["meta"]
    sr = int(meta.get("sample_rate", 24000))
    speed = float(meta.get("speed", 0.88))
    voice_name = str(meta.get("voice", "af_heart"))
    lang_code = str(meta.get("lang_code", "a"))
    bitrate = int(meta.get("bitrate", 64000))
    pause_s = float(meta.get("inter_beat_pause_s", 0.28))

    WAV_MASTER_DIR.mkdir(parents=True, exist_ok=True)
    SPACE_AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    SPACE_CAPTIONS_DIR.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)

    print(f"Loading Kokoro-82M (voice={voice_name}, lang={lang_code}, speed={speed}) on CPU...")
    model = KModel(repo_id="hexgrad/Kokoro-82M").to("cpu").eval()
    pipe = KPipeline(lang_code=lang_code, model=model, device="cpu")
    voice = pipe.load_voice(voice_name)

    chapters_manifest: list[dict[str, Any]] = []
    total_duration_s = 0.0

    for chapter in spec["chapters"]:
        cid = chapter["id"]
        chunks: list[np.ndarray] = []
        chapter_words: list[dict[str, Any]] = []
        chapter_beats: list[dict[str, Any]] = []
        chapter_cues: list[dict[str, Any]] = []

        cursor_s = 0.0
        for beat_idx, beat in enumerate(chapter["beats"]):
            bid = beat["id"]
            spoken = " ".join(beat["spoken"].split())
            display = " ".join(beat["display"].split())

            beat_start_s = cursor_s
            beat_words: list[dict[str, Any]] = []

            for result in pipe(spoken, voice=voice, speed=speed, split_pattern=None):
                audio = result.audio.numpy().astype(np.float32)
                seg_start_s = cursor_s

                for tok in result.tokens or []:
                    raw_text = (tok.text or "").strip()
                    if not raw_text or tok.start_ts is None or tok.end_ts is None:
                        continue
                    s_ts = round(seg_start_s + float(tok.start_ts), 3)
                    e_ts = round(seg_start_s + float(tok.end_ts), 3)
                    if e_ts < s_ts:
                        e_ts = s_ts

                    # Attach trailing punctuation onto the previous word for clean karaoke rendering
                    if _PUNCT_ONLY_RE.match(raw_text) and beat_words:
                        beat_words[-1]["w"] += raw_text
                        beat_words[-1]["e"] = max(beat_words[-1]["e"], e_ts)
                    else:
                        beat_words.append({"w": raw_text, "s": s_ts, "e": e_ts})

                chunks.append(audio)
                cursor_s += len(audio) / float(sr)

            beat_end_s = cursor_s

            # Resolve word-anchored visual cues within this beat
            scan_idx = 0
            for cue_idx, cue in enumerate(beat.get("cues", [])):
                cue_t, scan_idx = _resolve_anchor_time(
                    cue["at"], beat_words, scan_idx, cid, bid
                )
                chapter_cues.append(
                    {
                        "id": f"{bid}-c{cue_idx + 1}",
                        "t": round(cue_t, 3),
                        "state": cue["state"],
                        "beat_id": bid,
                        "anchor": cue["at"],
                    }
                )

            chapter_words.extend(beat_words)
            chapter_beats.append(
                {
                    "id": bid,
                    "start_s": round(beat_start_s, 3),
                    "end_s": round(beat_end_s, 3),
                    "text": display,
                    "stage": _validate_stage_block(beat.get("stage"), cid, bid),
                    "pause_after_beat": bool(beat.get("pause_after_beat", False)),
                }
            )

            # Add sculpted breath pause between beats (and subtle tail room at act end)
            beat_pause_s = float(beat.get("pause_s", pause_s))
            if beat_idx < len(chapter["beats"]) - 1:
                pause_samples = int(round(beat_pause_s * sr))
                chunks.append(np.zeros(pause_samples, dtype=np.float32))
                cursor_s += pause_samples / float(sr)
            else:
                tail_samples = int(round(0.55 * sr))
                chunks.append(np.zeros(tail_samples, dtype=np.float32))
                cursor_s += tail_samples / float(sr)

        raw_wav = np.concatenate(chunks)
        norm_wav = _normalize_loudness(raw_wav, target_dbfs=-16.0, peak_limit_dbfs=-1.5)

        wav_path = WAV_MASTER_DIR / f"{cid}.wav"
        m4a_path = SPACE_AUDIO_DIR / f"{cid}.m4a"
        vtt_path = SPACE_CAPTIONS_DIR / f"{cid}.vtt"

        sf.write(wav_path, norm_wav, sr, subtype="PCM_16")
        encoded_dur = _encode_aac_m4a(wav_path, m4a_path, bitrate=bitrate)

        # Clamp any trailing timestamps strictly inside encoded_dur
        for w in chapter_words:
            w["s"] = min(w["s"], round(encoded_dur, 3))
            w["e"] = min(max(w["e"], w["s"]), round(encoded_dur, 3))
        for b in chapter_beats:
            b["end_s"] = min(b["end_s"], round(encoded_dur, 3))

        # Calibrate subtle leading-silence offset between AAC waveform onset and first Kokoro token
        first_onset_s = _detect_leading_silence_s(norm_wav, sr)
        first_word_s = chapter_words[0]["s"] if chapter_words else 0.0
        # Small bounded offset calibration (ms)
        offset_ms = int(round(max(-60.0, min(60.0, (first_onset_s - first_word_s) * 1000.0))))

        _write_vtt(chapter_beats, vtt_path)

        total_duration_s += encoded_dur
        m4a_kb = m4a_path.stat().st_size / 1024.0
        print(
            f"  [{cid}] {chapter['title']}: {encoded_dur:.2f}s | {m4a_kb:.1f} KB | "
            f"{len(chapter_words)} words | {len(chapter_cues)} cues | offset={offset_ms}ms"
        )

        chapters_manifest.append(
            {
                "id": cid,
                "number": int(chapter["number"]),
                "title": chapter["title"],
                "summary": chapter["summary"],
                "audio": f"audio/{cid}.m4a",
                "captions": f"captions/{cid}.vtt",
                "duration_s": round(encoded_dur, 3),
                "offset_ms": offset_ms,
                "words": chapter_words,
                "beats": chapter_beats,
                "cues": sorted(chapter_cues, key=lambda c: c["t"]),
            }
        )

    active_ids = {ch["id"] for ch in chapters_manifest}
    for folder, suffix in ((SPACE_AUDIO_DIR, ".m4a"), (SPACE_CAPTIONS_DIR, ".vtt"), (WAV_MASTER_DIR, ".wav")):
        for existing in folder.glob(f"ch*{suffix}"):
            if existing.stem not in active_ids:
                existing.unlink()

    manifest = {
        "schema_version": "2.0.0",
        "title": meta["title"],
        "voice": voice_name,
        "lang_code": lang_code,
        "speed": speed,
        "sample_rate": sr,
        "bitrate": bitrate,
        "total_duration_s": round(total_duration_s, 2),
        "chapters": chapters_manifest,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    mins = math.floor(total_duration_s / 60)
    secs = int(round(total_duration_s - mins * 60))
    print(f"\nBuilt {len(chapters_manifest)} chapters: total duration {mins}m {secs:02d}s -> {MANIFEST_PATH}")
    return MANIFEST_PATH


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--sync-stage-only",
        action="store_true",
        help="Inject validated stage: blocks from script.yaml into existing manifest without re-synthesizing audio.",
    )
    args = parser.parse_args()
    if args.sync_stage_only:
        sync_stage_metadata()
    else:
        build_all_narration()
