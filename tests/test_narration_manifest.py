"""Automated tests verifying Kokoro-82M narration manifest, audio/VTT parity, and eval_4 hot-swap."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SPACE_DIR = PROJECT_ROOT / "space"


def _probe_m4a_duration(path: Path) -> float | None:
    afinfo = shutil.which("afinfo") or ("/usr/bin/afinfo" if Path("/usr/bin/afinfo").exists() else None)
    if not afinfo:
        return None
    out = subprocess.check_output([afinfo, str(path)], text=True)
    m = re.search(r"estimated duration:\s*([0-9.]+)\s*sec", out)
    return float(m.group(1)) if m else None


def test_narration_manifest_and_audio_files() -> None:
    manifest_path = SPACE_DIR / "data" / "narration_manifest.json"
    assert manifest_path.exists(), "Run scripts/build_narration.py first"

    manifest = json.loads(manifest_path.read_text())
    assert manifest["voice"] == "af_heart"
    assert manifest["speed"] == 0.88
    assert manifest["sample_rate"] == 24000
    assert len(manifest["chapters"]) == 7
    assert sorted(p.name for p in (SPACE_DIR / "audio").glob("ch*.m4a")) == [f"ch0{i}.m4a" for i in range(1, 8)]
    assert sorted(p.name for p in (SPACE_DIR / "captions").glob("ch*.vtt")) == [f"ch0{i}.vtt" for i in range(1, 8)]

    for idx, ch in enumerate(manifest["chapters"], start=1):
        assert ch["number"] == idx
        audio_path = SPACE_DIR / ch["audio"]
        vtt_path = SPACE_DIR / ch["captions"]
        assert audio_path.exists() and audio_path.stat().st_size > 10_000
        assert vtt_path.exists() and vtt_path.read_text().startswith("WEBVTT")

        dur = ch["duration_s"]
        assert 15.0 <= dur <= 180.0

        probed = _probe_m4a_duration(audio_path)
        if probed is not None:
            assert abs(probed - dur) <= 0.1, f"{ch['id']}: manifest={dur}, afinfo={probed}"

        # Monotonic word timestamps strictly bounded by audio duration
        prev_s = -1.0
        assert len(ch["words"]) >= 40
        for w in ch["words"]:
            assert w["s"] >= prev_s - 1e-6
            assert w["e"] >= w["s"]
            assert w["e"] <= dur + 0.05
            prev_s = w["s"]

        # Every cue resolved cleanly inside duration
        assert len(ch["cues"]) >= 3
        for cue in ch["cues"]:
            assert 0.0 <= cue["t"] <= dur

        # Every beat has a concise stage block obeying the hard text-diet budgets
        assert len(ch["beats"]) >= 2
        for beat in ch["beats"]:
            st = beat.get("stage")
            assert st and st.get("headline"), f"Missing stage.headline in {ch['id']}/{beat['id']}"
            assert len(st["headline"].split()) <= 8, f"Headline > 8 words: {st['headline']!r}"
            if st.get("subline"):
                assert len(st["subline"].split()) <= 12, f"Subline > 12 words: {st['subline']!r}"


def test_hot_swap_proof_is_genuine_contract_fix() -> None:
    bundle = json.loads((SPACE_DIR / "data" / "repro_bundle.json").read_text())
    sw = bundle["verify"]["hot_swap"]
    assert sw["prompt_id"] == "eval_4"
    assert sw["base_raw_format_ok"] is False
    assert sw["base_sqlite_valid"] is False
    assert sw["lora_raw_format_ok"] is True
    assert sw["lora_sqlite_valid"] is True
    assert sw["lora_exact_match"] is True
    assert sw["outputs_differ"] is True
    assert len(bundle["train_r8"]["loss_curve"]) >= 20
