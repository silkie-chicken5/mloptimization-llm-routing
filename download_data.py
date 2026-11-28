"""Download RouterBench (0-shot) from Hugging Face into data/raw/.
"""
from pathlib import Path

from huggingface_hub import hf_hub_download

RAW_DIR = Path(__file__).resolve().parent / "data" / "raw"
FILENAME = "routerbench_0shot.pkl"


def main():
    """Download the pickle unless it's already there."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    target = RAW_DIR / FILENAME

    if target.exists():
        print(f"Already downloaded: {target}")
        return

    path = hf_hub_download(
        repo_id="withmartian/routerbench",
        filename=FILENAME,
        repo_type="dataset",
        local_dir=RAW_DIR,
    )
    print(f"Saved to: {path}")


if __name__ == "__main__":
    main()
