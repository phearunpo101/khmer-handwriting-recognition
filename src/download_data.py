"""
Download the Thareah/khmer-handwriting dataset from Hugging Face Hub
into the local data/raw directory.
"""

import argparse
from pathlib import Path
from huggingface_hub import snapshot_download


def download_dataset(repo_id: str, output_dir: Path, revision: str = "main") -> Path:
    """Download dataset snapshot from Hugging Face Hub."""
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Downloading '{repo_id}' (revision: {revision}) to '{output_dir}'...")
    local_path = snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        revision=revision,
        local_dir=str(output_dir),
    )
    print(f"Download completed at: {local_path}")

    # Verify expected splits and metadata files
    for split in ("train", "validation", "test"):
        split_dir = output_dir / split
        meta_file = split_dir / "metadata.jsonl"
        if meta_file.exists():
            with open(meta_file, "r", encoding="utf-8") as f:
                n_lines = sum(1 for _ in f)
            n_imgs = len(list(split_dir.glob("*.jpg"))) + len(list(split_dir.glob("*.png")))
            print(f"  [{split}] metadata entries: {n_lines}, image files: {n_imgs}")
        else:
            print(f"  [{split}] WARNING: metadata.jsonl not found!")

    return Path(local_path)


def main():
    parser = argparse.ArgumentParser(description="Download Thareah/khmer-handwriting dataset.")
    parser.add_argument(
        "--repo-id",
        type=str,
        default="Thareah/khmer-handwriting",
        help="Hugging Face dataset repository ID.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data/raw",
        help="Destination directory for raw dataset files.",
    )
    parser.add_argument(
        "--revision",
        type=str,
        default="main",
        help="Dataset git revision / branch.",
    )
    args = parser.parse_args()
    download_dataset(args.repo_id, Path(args.output_dir), args.revision)


if __name__ == "__main__":
    main()
