from huggingface_hub import snapshot_download
import config

snapshot_download(
    "nikhilr01/danbooru-face-crops-128",
    repo_type="dataset",
    local_dir=config.DATA_DIR / "danbooru",
    allow_patterns=["tags.json", "data/train-*.parquet", "data/validation-*.parquet", "data/test-*.parquet"]
)