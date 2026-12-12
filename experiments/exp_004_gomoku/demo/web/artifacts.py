"""Allowlist for the Gomoku Web Demo's weights-only checkpoint."""

from functools import lru_cache
from hashlib import file_digest
import json
import os
from pathlib import Path

ARTIFACT_ID = "enhanced-ddqn-1m"
TRANSITIONS = 1_000_004
SHA256 = "daffb6c2a4a9def5e81faba5a41bef9bd2a9019c866c7f29e4e86b118b950c27"
ARTIFACT_DIR = Path(os.environ.get("GOMOKU_AI_MODELS", "models")).resolve()
STEM = "ddqn-enhanced"


class ArtifactError(ValueError):
    """An expected failure with a message suitable for the browser."""


def _signature(path: Path) -> tuple:
    stat = path.stat()
    return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


@lru_cache(maxsize=2)
def _verify(weights: Path, manifest: Path, weights_signature: tuple, manifest_signature: tuple) -> Path:
    with manifest.open(encoding="utf-8") as stream:
        record = json.load(stream)
    metadata = record["metadata"]
    config = metadata["config"]
    expected = (1, "freestyle-15-current-player-v1", "ddqn", "global_context_v1", "enhanced")
    fields = ("schema", "rules", "kind", "architecture", "training_mode")
    if (
        tuple(metadata.get(field) for field in fields) != expected
        or metadata["stats"]["transitions"] != TRANSITIONS
        or (config["width"], config["blocks"], config["global_context"]) != (64, 4, True)
        or record["sha256"][weights.name] != SHA256
    ):
        raise ArtifactError("Enhanced DDQN 的 manifest 與核准版本不符。")
    with weights.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    if digest != SHA256 or _signature(weights) != weights_signature or _signature(manifest) != manifest_signature:
        raise ArtifactError("Enhanced DDQN 權重的 SHA-256 不符，或檔案在驗證期間變更。")
    return weights


def verified_weights(artifact_id: str) -> Path:
    if artifact_id != ARTIFACT_ID:
        raise ArtifactError("未核准的模型 Artifact ID。")
    try:
        weights = (ARTIFACT_DIR / f"{STEM}.model.pt").resolve(strict=True)
        manifest = (ARTIFACT_DIR / f"{STEM}.json").resolve(strict=True)
        if weights.parent != ARTIFACT_DIR or manifest.parent != ARTIFACT_DIR:
            raise ArtifactError("模型檔案須位於核准目錄。")
        return _verify(weights, manifest, _signature(weights), _signature(manifest))
    except FileNotFoundError as exc:
        raise ArtifactError("找不到 Enhanced DDQN 權重或 manifest。") from exc
    except (OSError, KeyError, TypeError, json.JSONDecodeError) as exc:
        raise ArtifactError("無法讀取 Enhanced DDQN 權重或 manifest。") from exc
