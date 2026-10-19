"""Checked, reproducible BAM subsampling using an external samtools executable."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

from ctdna_bert import __version__
from ctdna_bert.bam.mixing import compute_sampling_plan
from ctdna_bert.mixture import validate_proportions


@dataclass(frozen=True)
class BamSource:
    name: str
    proportion: float
    path: Path


@dataclass(frozen=True)
class MixConfig:
    prefix: str
    output_dir: Path
    replicates: int = 1
    target_total_reads: int = 30_000_000
    seed: int = 7
    threads: int = 1
    sort_memory: str = "256M"
    exclude_flags: int = 4

    def validate(self, source_count: int) -> None:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", self.prefix):
            raise ValueError("prefix must start with a letter or digit and contain only letters, digits, _, . or -")
        for name in ("replicates", "target_total_reads", "threads"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError("seed must be a non-negative integer")
        if self.seed + self.replicates * source_count - 1 > 2**31 - 1:
            raise ValueError("seed plus the number of source/replicate combinations must fit in a signed 32-bit integer")
        if not re.fullmatch(r"[1-9][0-9]*(?:[KMG])?", self.sort_memory):
            raise ValueError("sort_memory must be a positive byte count or K/M/G size, for example 256M")
        if not isinstance(self.exclude_flags, int) or not 0 <= self.exclude_flags <= 0xFFF or not self.exclude_flags & 4:
            raise ValueError("exclude_flags must be a SAM flag mask including UNMAP (0x4)")


class Samtools:
    def __init__(self, executable: str = "samtools") -> None:
        resolved = shutil.which(executable)
        if not resolved:
            raise ValueError(f"samtools executable not found: {executable}; install samtools >=1.15 or use --samtools")
        self.executable = str(Path(resolved).resolve())
        self.commands: list[dict[str, object]] = []
        self.version = self.run("--version").splitlines()[0]
        match = re.search(r"samtools (\d+)\.(\d+)", self.version)
        if not match or tuple(map(int, match.groups())) < (1, 15):
            raise ValueError(f"samtools >=1.15 is required; found {self.version}")

    def run(self, *arguments: str) -> str:
        command = [self.executable, *map(str, arguments)]
        entry: dict[str, object] = {"argv": command}
        self.commands.append(entry)
        result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace")
        entry.update(returncode=result.returncode, stderr=result.stderr.strip())
        if result.returncode:
            raise RuntimeError(f"samtools {arguments[0]} failed (exit {result.returncode}): {result.stderr.strip()}")
        return result.stdout

    def count(self, path: Path, exclude_flags: int) -> int:
        raw = self.run("view", "-c", "-F", str(exclude_flags), str(path)).strip()
        try:
            count = int(raw)
        except ValueError as exc:
            raise RuntimeError(f"samtools returned an invalid alignment count for {path}: {raw!r}") from exc
        if count < 0:
            raise RuntimeError(f"samtools returned a negative alignment count for {path}")
        return count


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _identity(path: Path) -> dict[str, int]:
    stat = path.stat()
    return {"size_bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns, "device": stat.st_dev, "inode": stat.st_ino}


def _sequence_dictionary(header: str) -> list[dict[str, str]]:
    sequences = []
    for line in header.splitlines():
        if line.startswith("@SQ\t"):
            fields = dict(field.split(":", 1) for field in line.split("\t")[1:] if ":" in field)
            if not fields.get("SN") or not fields.get("LN", "").isdigit() or int(fields["LN"]) <= 0:
                raise ValueError("BAM header has an invalid @SQ reference record")
            sequences.append(fields)
    if not sequences or len({record["SN"] for record in sequences}) != len(sequences):
        raise ValueError("BAM header must contain unique @SQ reference names")
    return sequences


def _check_references(reference: list[dict[str, str]], current: list[dict[str, str]], name: str) -> None:
    if [(item["SN"], item["LN"]) for item in reference] != [(item["SN"], item["LN"]) for item in current]:
        raise ValueError(f"Reference names, lengths or ordering differ for source {name}; use the same reference assembly")
    for first, second in zip(reference, current):
        if first.get("M5") and second.get("M5") and first["M5"] != second["M5"]:
            raise ValueError(f"Reference M5 checksums differ for source {name}, contig {first['SN']}")


def build_mix_plan(sources: list[BamSource], config: MixConfig, samtools: Samtools) -> dict[str, object]:
    if len(sources) < 2:
        raise ValueError("At least two BAM sources are required, including any zero-proportion sources")
    config.validate(len(sources))
    names = [source.name for source in sources]
    if len(set(names)) != len(names):
        raise ValueError("Source names must be unique")
    validate_proportions({source.name: source.proportion for source in sources})
    records = []
    reference = None
    seen_files: set[tuple[int, int]] = set()
    for source in sources:
        path = source.path.expanduser().resolve()
        if not path.is_file() or path.suffix.lower() != ".bam":
            raise ValueError(f"Input BAM does not exist or is not a .bam file: {path}")
        identity = _identity(path)
        file_key = (identity["device"], identity["inode"])
        if file_key in seen_files:
            raise ValueError(f"The same input BAM was supplied more than once: {path}")
        seen_files.add(file_key)
        samtools.run("quickcheck", "-v", str(path))
        header = samtools.run("view", "-H", "--no-PG", str(path))
        sequences = _sequence_dictionary(header)
        if reference is not None:
            _check_references(reference, sequences, source.name)
            # An earlier BAM may omit M5. Retain later known values so all
            # subsequent sources are checked against every available checksum.
            for known, current in zip(reference, sequences):
                if not known.get("M5") and current.get("M5"):
                    known["M5"] = current["M5"]
        else:
            reference = sequences
        count = samtools.count(path, config.exclude_flags)
        if _identity(path) != identity:
            raise ValueError(f"Input BAM changed while planning: {path}")
        records.append({
            "name": source.name, "path": str(path), "proportion": float(source.proportion),
            "available_reads": count, "file_identity": identity,
            "header_sha256": hashlib.sha256(header.encode()).hexdigest(),
        })
    sampling = compute_sampling_plan(
        config.target_total_reads,
        {source.name: source.proportion for source in sources},
        {record["name"]: record["available_reads"] for record in records},
    )
    for record in records:
        record["desired_reads"] = sampling.desired_reads[record["name"]]
        record["subsample_fraction"] = sampling.subsample_fractions[record["name"]]
    return {
        "schema_version": 1, "package_version": __version__, "created_at": _now(), "status": "planned",
        "prefix": config.prefix, "output_dir": str(config.output_dir.expanduser().resolve()),
        "replicates": config.replicates, "target_total_reads": config.target_total_reads,
        "count_unit": "mapped alignment records passing exclude_flags; not read pairs or unique molecules",
        "exclude_flags": config.exclude_flags, "sampling": "samtools template-name Bernoulli subsampling",
        "exact_total": False, "seed": config.seed,
        "seed_rule": "seed + (replicate - 1) * source_count + zero_based_source_index",
        "threads": config.threads, "sort_memory_per_thread": config.sort_memory,
        "samtools_version": samtools.version, "sources": records, "warnings": sampling.warnings,
        "reference_validation": "ordered SN/LN and M5 where both provided; no full FASTA identity check",
        "commands": list(samtools.commands),
    }


def output_paths(config: MixConfig, replicate: int) -> tuple[Path, Path, Path]:
    bam = config.output_dir.expanduser().resolve() / f"{config.prefix}_{replicate}.bam"
    return bam, Path(f"{bam}.bai"), bam.with_suffix(".manifest.json")


def _check_outputs(config: MixConfig) -> None:
    for replicate in range(1, config.replicates + 1):
        bam, index, manifest = output_paths(config, replicate)
        for path in (bam, index, manifest, Path(f"{bam}.csi"), bam.with_suffix(".bai"), bam.with_suffix(".csi")):
            if os.path.lexists(path):
                raise FileExistsError(f"Refusing to overwrite existing output: {path}; choose another prefix or directory")


@contextmanager
def _output_lock(config: MixConfig) -> Iterator[None]:
    directory = config.output_dir.expanduser().resolve()
    directory.mkdir(parents=True, exist_ok=True)
    lock = directory / f".{config.prefix}.mix.lock"
    try:
        descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError as exc:
        raise FileExistsError(f"Another run or stale lock exists: {lock}; check the recorded PID before removing it") from exc
    try:
        with os.fdopen(descriptor, "w") as handle:
            json.dump({"pid": os.getpid(), "created_at": _now()}, handle)
        yield
    finally:
        lock.unlink(missing_ok=True)


def _publish(files: list[tuple[Path, Path]]) -> None:
    """Publish with no-overwrite hard links; the manifest is the completion marker."""
    published = []
    try:
        for staged, final in files:
            os.link(staged, final)
            published.append(final)
    except BaseException:
        for path in reversed(published):
            path.unlink(missing_ok=True)
        raise


def execute_mix_plan(plan: dict[str, object], config: MixConfig, samtools: Samtools) -> list[Path]:
    config = replace(config, output_dir=config.output_dir.expanduser().resolve())
    config.validate(len(plan["sources"]))
    for key, expected in {
        "prefix": config.prefix, "output_dir": str(config.output_dir), "replicates": config.replicates,
        "target_total_reads": config.target_total_reads, "seed": config.seed, "threads": config.threads,
        "sort_memory_per_thread": config.sort_memory, "exclude_flags": config.exclude_flags,
        "samtools_version": samtools.version,
    }.items():
        if plan.get(key) != expected:
            raise ValueError(f"Plan/config mismatch for {key}; build a fresh plan before execution")
    if plan["warnings"]:
        raise ValueError("Cannot subsample the requested mixture: " + "; ".join(plan["warnings"]))
    completed = []
    with _output_lock(config):
        _check_outputs(config)
        for replicate in range(1, config.replicates + 1):
            started = _now()
            command_start = len(samtools.commands)
            try:
                with tempfile.TemporaryDirectory(prefix=f".{config.prefix}_{replicate}.", dir=config.output_dir) as temporary:
                    stage = Path(temporary)
                    sampled = []
                    observed = []
                    for source_index, source in enumerate(plan["sources"]):
                        path = Path(source["path"])
                        if _identity(path) != source["file_identity"]:
                            raise ValueError(f"Input BAM changed since planning: {path}")
                        seed = config.seed + (replicate - 1) * len(plan["sources"]) + source_index
                        raw = stage / f"source_{source_index}.bam"
                        sorted_bam = stage / f"source_{source_index}.sorted.bam"
                        actual = 0
                        fraction = source["subsample_fraction"]
                        if fraction > 0:
                            samtools.run(
                                "view", "-b", "-@", str(config.threads - 1), "-F", str(config.exclude_flags),
                                "--subsample", format(fraction, ".17g"), "--subsample-seed", str(seed),
                                "-o", str(raw), str(path),
                            )
                            actual = samtools.count(raw, config.exclude_flags)
                            samtools.run(
                                "sort", "-@", str(config.threads - 1), "-m", config.sort_memory,
                                "-T", str(stage / f"sort_{source_index}"), "-o", str(sorted_bam), str(raw),
                            )
                            raw.unlink()
                            sampled.append(sorted_bam)
                        observed.append({**source, "subsample_seed": seed, "actual_reads": actual})
                    total = sum(source["actual_reads"] for source in observed)
                    if total == 0:
                        raise RuntimeError("Subsampling produced no eligible alignments; increase the target or change the seed")
                    for source in observed:
                        source["actual_proportion"] = source["actual_reads"] / total
                    candidate = stage / "mixture.bam"
                    if len(sampled) == 1:
                        sampled[0].rename(candidate)
                    else:
                        # Each input has been coordinate-sorted using the same ordered reference dictionary.
                        samtools.run("merge", "-@", str(config.threads - 1), "-o", str(candidate), *map(str, sampled))
                    samtools.run("quickcheck", "-v", str(candidate))
                    final_count = samtools.count(candidate, config.exclude_flags)
                    if final_count != total:
                        raise RuntimeError(f"Merged alignment count {final_count} differs from sampled count {total}")
                    candidate_index = Path(f"{candidate}.bai")
                    samtools.run("index", "-@", str(config.threads - 1), str(candidate), str(candidate_index))
                    for source in plan["sources"]:
                        if _identity(Path(source["path"])) != source["file_identity"]:
                            raise ValueError(f"Input BAM changed during sampling: {source['path']}")
                    bam, index, manifest_path = output_paths(config, replicate)
                    manifest = {
                        **plan, "status": "complete", "replicate": replicate,
                        "started_at": started, "finished_at": _now(), "sources": observed,
                        "actual_total_reads": total, "target_deviation_reads": total - config.target_total_reads,
                        "output_bam": str(bam), "output_index": str(index),
                        "output_size_bytes": candidate.stat().st_size,
                        "commands": list(plan["commands"]) + samtools.commands[command_start:],
                    }
                    candidate_manifest = stage / "manifest.json"
                    candidate_manifest.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
                    _publish([(candidate, bam), (candidate_index, index), (candidate_manifest, manifest_path)])
                    completed.append(manifest_path)
            except BaseException as exc:
                failure = config.output_dir / f"{config.prefix}_{replicate}.failed.{uuid.uuid4().hex[:12]}.json"
                failure.write_text(json.dumps({
                    **plan, "status": "failed", "replicate": replicate, "error": str(exc),
                    "error_type": type(exc).__name__,
                    "started_at": started, "finished_at": _now(),
                    "completed_manifests": list(map(str, completed)),
                    "commands": list(plan["commands"]) + samtools.commands[command_start:],
                }, indent=2, allow_nan=False) + "\n", encoding="utf-8")
                if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                    raise
                raise RuntimeError(f"{exc}. Failure report: {failure}") from exc
    return completed
