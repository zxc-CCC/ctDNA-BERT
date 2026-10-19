"""Select local model inputs without depending on a checkpoint's name."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from importlib.metadata import version as package_version
from pathlib import Path

from ctdna_bert.training.provenance import checkpoint_fingerprint, sha256_file


def validate_weight_runtime(path: str | Path) -> str:
    """Fail before registration when the selected weights cannot be loaded safely."""
    selected = Path(path)
    if selected.is_dir():
        if any((selected / name).is_file() for name in ('model.safetensors', 'model.safetensors.index.json')):
            return 'safetensors'
        if not any((selected / name).is_file() for name in ('pytorch_model.bin', 'pytorch_model.bin.index.json')):
            raise ValueError('A model directory needs standard model weight filenames; select a single file for custom names')
    elif selected.suffix == '.safetensors':
        return 'safetensors'
    from packaging.version import Version

    torch_version = package_version('torch')
    if Version(torch_version) < Version('2.6'):
        raise ValueError(f'.bin weights require torch >=2.6; installed torch is {torch_version}. '
                         'Supply safetensors weights or use a compatible separate environment.')
    return 'pytorch_bin'


@dataclass(frozen=True)
class CheckpointSource:
    path: Path
    config: Path
    weights: tuple[tuple[Path, str], ...]

    def fingerprint(self) -> dict[str, object]:
        if self.path.is_dir():
            return checkpoint_fingerprint(self.path)
        files = {"config.json": sha256_file(self.config), self.path.name: sha256_file(self.path)}
        digest = hashlib.sha256(json.dumps(files, sort_keys=True).encode("utf-8")).hexdigest()
        return {"path": str(self.path), "config_path": str(self.config), "sha256": digest, "files": files}


def select_checkpoint(path: str | Path, *, config: str | Path | None = None) -> CheckpointSource:
    """Resolve a save_pretrained directory or one unsharded weight file and its config."""
    selected = Path(path).expanduser().resolve()
    if selected.is_dir():
        if config is not None:
            raise ValueError("--config is only for a single weight file; a checkpoint directory uses its own config.json")
        validate_weight_runtime(selected)
        identity = checkpoint_fingerprint(selected)
        weights = tuple((selected / name, name) for name in identity["files"] if name != "config.json")
        return CheckpointSource(selected, selected / "config.json", weights)
    if not selected.is_file():
        raise ValueError(f"Select an existing local checkpoint directory or weight file: {selected}")
    if selected.suffix not in {".safetensors", ".bin"}:
        raise ValueError("A single weight file must be .safetensors or .bin; select the directory for sharded checkpoints")
    if re.search(r"-\d+-of-\d+\.(?:safetensors|bin)$", selected.name):
        raise ValueError("Select the complete checkpoint directory, not an individual weight shard")
    for index_path in selected.parent.glob("*.index.json"):
        index = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map = index.get("weight_map") if isinstance(index, dict) else None
        if isinstance(weight_map, dict) and selected.name in weight_map.values():
            raise ValueError("Select the complete checkpoint directory, not a weight file referenced by a shard index")
    configuration = Path(config).expanduser().resolve() if config is not None else selected.parent / "config.json"
    if not configuration.is_file():
        raise ValueError("A weight file needs its saved configuration; supply --config PATH or an adjacent config.json")
    validate_weight_runtime(selected)
    canonical_name = "model.safetensors" if selected.suffix == ".safetensors" else "pytorch_model.bin"
    return CheckpointSource(selected, configuration, ((selected, canonical_name),))
