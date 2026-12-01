"""Stage and publish the interactive Static Space to Hugging Face (`Qaadir/LoRA`)."""

from __future__ import annotations

import argparse
import shutil
import tempfile
from pathlib import Path

from huggingface_hub import HfApi

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_REPO_ID = "Qaadir/LoRA"

SPACE_README = """---
title: LoRA — One Broken Query, 0.0689% New Weights
emoji: 🔬
colorFrom: gray
colorTo: green
sdk: static
app_file: index.html
pinned: false
license: mit
short_description: Minimalist dark 7-act LoRA documentary & Evidence Lab
---

# LoRA — One Broken Query, 0.0689% New Weights

Minimalist dark-mode, audio-synchronized 7-act interactive documentary + complete Evidence Lab for **Hu et al. (2021), *LoRA: Low-Rank Adaptation of Large Language Models* (`arXiv:2106.09685v2`)** on Meta Llama 3.2 1B Instruct.

- **Source-of-Truth Artifacts:** [`Qaadir/LoRA-repro-artifacts`](https://huggingface.co/datasets/Qaadir/LoRA-repro-artifacts)
- **PEFT LoRA Adapters:** [`Qaadir/LoRA-Llama-3.2-1B-SQL`](https://huggingface.co/Qaadir/LoRA-Llama-3.2-1B-SQL)
- **GitHub Codebase & Reports:** [`AbQaadir/LoRA`](https://github.com/AbQaadir/LoRA)
"""


def publish_space(repo_id: str = DEFAULT_REPO_ID, dry_run: bool = False) -> None:
    space_src = PROJECT_ROOT / "space"
    if not (space_src / "data" / "repro_bundle.json").exists():
        raise FileNotFoundError(
            "Missing space/data/repro_bundle.json. Run `python scripts/export_space_bundle.py` first."
        )
    if not (space_src / "data" / "narration_manifest.json").exists():
        raise FileNotFoundError(
            "Missing space/data/narration_manifest.json. Run `python scripts/build_narration.py` first."
        )

    with tempfile.TemporaryDirectory(prefix="lora_hf_space_") as tmp:
        stage = Path(tmp)
        for fname in ("index.html", "styles.css", "app.js"):
            shutil.copy2(space_src / fname, stage / fname)

        for folder_name in ("data", "figures", "audio", "captions"):
            src_dir = space_src / folder_name
            if not src_dir.exists():
                raise FileNotFoundError(f"Missing required Space folder: {src_dir}")
            shutil.copytree(src_dir, stage / folder_name)

        shutil.copy2(PROJECT_ROOT / "LICENSE", stage / "LICENSE")
        (stage / "README.md").write_text(SPACE_README)

        staged_files = sorted(p.relative_to(stage).as_posix() for p in stage.rglob("*") if p.is_file())
        total_mb = sum(p.stat().st_size for p in stage.rglob("*") if p.is_file()) / (1024**2)
        print(f"Staged {len(staged_files)} files ({total_mb:.2f} MiB) for HF Space `{repo_id}`:", staged_files)
        if dry_run:
            return

        api = HfApi()
        api.create_repo(
            repo_id=repo_id,
            repo_type="space",
            space_sdk="static",
            exist_ok=True,
            private=False,
        )
        api.upload_folder(
            folder_path=str(stage),
            repo_id=repo_id,
            repo_type="space",
            commit_message="Redesign Space in minimalist Obsidian dark mode with 7-act documentary storyline, animated SVGs, and dark plots",
            delete_patterns=["*"],
        )
        print(f"Published Space: https://huggingface.co/spaces/{repo_id}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    publish_space(repo_id=args.repo_id, dry_run=args.dry_run)
