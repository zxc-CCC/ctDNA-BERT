"""Standard BERT MLM and binary fine-tuning, with no auxiliary objectives."""

from __future__ import annotations

import json
import math
import os
import random
import tempfile
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path

from ctdna_bert.training.data import ReadDataset, load_sample_manifest, tensorize_batch, validate_partitions
from ctdna_bert.training.provenance import (
    checkpoint_fingerprint,
    fingerprint_path,
    load_local_tokenizer,
    tokenizer_fingerprint,
    utc_now,
    validate_model_tokenizer,
    write_manifest,
)

STAGES = {"mlm", "tissue", "xenograft"}


@dataclass(frozen=True)
class TrainOptions:
    stage: str
    train_dataset: Path
    eval_dataset: Path
    sample_manifest: Path
    output_dir: Path
    tokenizer: Path
    init_checkpoint: Path | None = None
    model_config: Path | None = None
    label_map: Path | None = None
    max_steps: int | None = None
    epochs: int = 1
    batch_size: int = 256
    eval_steps: int = 0
    learning_rate: float = 1e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.0
    seed: int = 42
    device: str = "cpu"
    precision: str = "fp32"
    cpu_threads: int = 1
    masking_policy: str = "tokenizer"
    max_grad_norm: float = 1.0
    checkpoint_selection: str = "lowest-eval-loss"

    def validate(self) -> None:
        if self.stage not in STAGES:
            raise ValueError(f"Unknown training stage: {self.stage}")
        for name in ("epochs", "batch_size", "cpu_threads"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.max_steps is not None and (isinstance(self.max_steps, bool) or not isinstance(self.max_steps, int)
                                           or self.max_steps <= 0):
            raise ValueError("max_steps must be a positive integer")
        if isinstance(self.eval_steps, bool) or not isinstance(self.eval_steps, int) or self.eval_steps < 0:
            raise ValueError("eval_steps must be a non-negative integer")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or not 0 <= self.seed < 2**32:
            raise ValueError("seed must be an integer between 0 and 2**32 - 1")
        for name in ("learning_rate", "weight_decay", "warmup_ratio", "max_grad_norm"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative")
        if self.learning_rate == 0 or self.warmup_ratio >= 1:
            raise ValueError("learning_rate must be positive and warmup_ratio must be below one")
        if self.precision not in {"fp32", "bf16"}:
            raise ValueError("precision must be fp32 or bf16")
        if self.masking_policy not in {"tokenizer", "controls-only"}:
            raise ValueError("masking_policy must be tokenizer or controls-only")
        if self.checkpoint_selection not in {"lowest-eval-loss", "last"}:
            raise ValueError("checkpoint_selection must be lowest-eval-loss or last")
        if self.stage != "mlm" and (self.init_checkpoint is None or self.label_map is None):
            raise ValueError("Binary fine-tuning requires --init-checkpoint and an explicit --label-map")
        if self.model_config is not None and self.init_checkpoint is not None:
            raise ValueError("Use --model-config for initialization or --init-checkpoint for transfer, not both")
        if self.stage != "mlm" and self.model_config is not None:
            raise ValueError("Supervised stages transfer a local checkpoint; --model-config applies only to MLM")
        if self.stage == "mlm" and self.label_map is not None:
            raise ValueError("MLM has no classification objective; --label-map applies only to supervised fine-tuning")


def load_label_map(path: str | Path) -> dict[str, int]:
    mapping = json.loads(Path(path).read_text(encoding="utf-8"))
    if (not isinstance(mapping, dict) or len(mapping) != 2
            or any(not isinstance(name, str) or not name.strip() for name in mapping)
            or any(isinstance(value, bool) or not isinstance(value, int) for value in mapping.values())
            or set(mapping.values()) != {0, 1}):
        raise ValueError("--label-map must map exactly two nonempty class names to distinct integer IDs 0 and 1")
    return mapping


def seed_everything(seed: int) -> None:
    import numpy as np
    import torch

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


class MlmMasker:
    """15% Bernoulli selection and the standard 80/10/10 corruption rule.

    The default respects all special IDs saved by the tokenizer. The optional
    controls-only policy makes molecular added tokens eligible for masking.
    """

    def __init__(self, tokenizer, seed: int, masking_policy: str = "tokenizer"):
        import torch

        if masking_policy not in {"tokenizer", "controls-only"}:
            raise ValueError("masking_policy must be tokenizer or controls-only")
        self.generator = torch.Generator().manual_seed(seed)
        self.excluded_ids = (set(tokenizer.all_special_ids) if masking_policy == "tokenizer" else
                             {getattr(tokenizer, f"{name}_token_id") for name in ("unk", "cls", "sep", "pad", "mask")})
        self.mask_id = tokenizer.mask_token_id
        self.vocab_size = len(tokenizer)

    def __call__(self, batch):
        import torch

        original = batch["input_ids"]
        eligible = batch["attention_mask"].bool()
        for control in self.excluded_ids:
            eligible &= original != control
        selected = (torch.rand(original.shape, generator=self.generator) < 0.15) & eligible
        labels = original.clone()
        labels[~selected] = -100
        corrupted = original.clone()
        choices = torch.rand(original.shape, generator=self.generator)
        corrupted[selected & (choices < 0.8)] = self.mask_id
        random_positions = selected & (choices >= 0.8) & (choices < 0.9)
        random_ids = torch.randint(self.vocab_size, original.shape, generator=self.generator)
        corrupted[random_positions] = random_ids[random_positions]
        return {**batch, "input_ids": corrupted, "labels": labels}, int(selected.sum())


def _device(name: str):
    import torch

    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable")
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS was requested but is unavailable")
    return device


def _autocast(options: TrainOptions, device):
    import torch

    if options.precision == "fp32":
        return nullcontext()
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("bf16 training is supported only on CPU or CUDA")
    if device.type == "cuda" and not torch.cuda.is_bf16_supported():
        raise ValueError("The selected CUDA device does not support bfloat16")
    return torch.autocast(device_type=device.type, dtype=torch.bfloat16)


def _initialize_model(options: TrainOptions, tokenizer, token_hash):
    from transformers import BertConfig, BertForMaskedLM, BertForSequenceClassification

    label_map = load_label_map(options.label_map) if options.label_map is not None else None
    source = None
    loading = {}
    if options.init_checkpoint is not None:
        source = checkpoint_fingerprint(options.init_checkpoint)
        if json.loads((Path(source["path"]) / "config.json").read_text(encoding="utf-8")).get("model_type") != "bert":
            raise ValueError("Initialization requires a standard BERT checkpoint")
        config = BertConfig.from_pretrained(str(options.init_checkpoint), local_files_only=True)
        if config.model_type != "bert":
            raise ValueError("Initialization requires a standard BERT checkpoint")
        if label_map is not None:
            config.num_labels = 2
            config.label2id = label_map
            config.id2label = {value: name for name, value in label_map.items()}
            config.problem_type = "single_label_classification"
        model_class = BertForMaskedLM if options.stage == "mlm" else BertForSequenceClassification
        model, loading = model_class.from_pretrained(
            str(options.init_checkpoint), config=config, local_files_only=True,
            output_loading_info=True, attn_implementation="eager",
        )
        missing_encoder = [name for name in loading.get("missing_keys", [])
                           if "embeddings." in name or "encoder." in name]
        if missing_encoder or loading.get("mismatched_keys"):
            raise ValueError(f"Initialization checkpoint is missing or mismatches encoder weights: {missing_encoder}")
    else:
        config = (BertConfig.from_json_file(str(options.model_config)) if options.model_config else
                  BertConfig(vocab_size=len(tokenizer), max_position_embeddings=64, type_vocab_size=2,
                             pad_token_id=tokenizer.pad_token_id))
        config._attn_implementation = "eager"
        model = BertForMaskedLM(config)
    validate_model_tokenizer(model, tokenizer, token_hash)
    if model.config.is_decoder or model.config.is_encoder_decoder or model.config.add_cross_attention:
        raise ValueError("These entrypoints require a bidirectional BERT encoder without cross-attention")
    model.config.ctdna_bert_tokenizer_sha256 = token_hash["sha256"]
    model.config.ctdna_bert_stage = options.stage
    model.config.ctdna_bert_seed = options.seed
    model.config.ctdna_bert_max_grad_norm = options.max_grad_norm
    model.config.ctdna_bert_checkpoint_selection = options.checkpoint_selection
    if options.stage == "mlm":
        model.config.ctdna_bert_masking_policy = options.masking_policy
    elif hasattr(model.config, "ctdna_bert_masking_policy"):
        delattr(model.config, "ctdna_bert_masking_policy")
    model.config.ctdna_bert_objective = "masked_language_modeling" if options.stage == "mlm" else "two_class_cross_entropy"
    return model, label_map, source, loading


def _evaluate(model, loader, options, tokenizer, device):
    import torch

    masker = MlmMasker(tokenizer, options.seed + 10_000, options.masking_policy) if options.stage == "mlm" else None
    previous = model.training
    model.eval()
    total_loss = 0.0
    total_weight = 0
    with torch.no_grad():
        for rows in loader:
            batch = tensorize_batch(rows, model.config, require_labels=options.stage != "mlm")
            if masker is not None:
                batch, weight = masker(batch)
            else:
                weight = len(rows)
            if weight == 0:
                continue
            batch = {name: value.to(device) for name, value in batch.items()}
            with _autocast(options, device):
                loss = model(**batch).loss
            if not torch.isfinite(loss):
                raise RuntimeError("Evaluation loss is not finite")
            total_loss += float(loss.detach().cpu()) * weight
            total_weight += weight
    model.train(previous)
    if total_weight == 0:
        raise ValueError("Evaluation has no eligible masked positions; increase the evaluation data or token length")
    return total_loss / total_weight, total_weight


def _save_checkpoint(model, tokenizer, root: Path, step: int, evaluation_loss: float, token_hash):
    parent = root / "checkpoints"
    parent.mkdir(exist_ok=True)
    final = parent / f"step-{step:08d}"
    with tempfile.TemporaryDirectory(prefix=".checkpoint-", dir=parent) as temporary:
        staged = Path(temporary) / "model"
        model.save_pretrained(str(staged), safe_serialization=True)
        tokenizer.save_pretrained(str(staged))
        fingerprint = checkpoint_fingerprint(staged)
        fingerprint["path"] = str(final)
        write_manifest(staged / "checkpoint_manifest.json", {
            "step": step, "eval_loss": evaluation_loss, "checkpoint": fingerprint,
            "tokenizer": token_hash, "objective": model.config.ctdna_bert_objective,
            "seed": model.config.ctdna_bert_seed,
            "masking_policy": getattr(model.config, "ctdna_bert_masking_policy", None),
            "max_grad_norm": model.config.ctdna_bert_max_grad_norm,
            "checkpoint_selection": model.config.ctdna_bert_checkpoint_selection,
            "warmup_steps": model.config.ctdna_bert_warmup_steps,
        })
        staged.rename(final)
    return final, fingerprint


def train(options: TrainOptions) -> dict[str, object]:
    import torch
    import transformers
    from torch.utils.data import DataLoader
    from transformers import get_linear_schedule_with_warmup

    options.validate()
    output = options.output_dir.expanduser().resolve()
    if os.path.lexists(output):
        raise FileExistsError(f"Refusing to reuse an existing training output directory: {output}")
    for source in (options.train_dataset, options.eval_dataset, options.tokenizer, options.init_checkpoint):
        if source is not None:
            source_path = Path(source).expanduser().resolve()
            if source_path.is_dir() and output.is_relative_to(source_path):
                raise ValueError("Training outputs must be outside input dataset, tokenizer and checkpoint directories")
    torch.set_num_threads(options.cpu_threads)
    seed_everything(options.seed)
    tokenizer = load_local_tokenizer(options.tokenizer)
    token_hash = tokenizer_fingerprint(options.tokenizer)
    train_data = ReadDataset(options.train_dataset)
    evaluation_data = None
    try:
        evaluation_data = ReadDataset(options.eval_dataset)
        partitions = validate_partitions(train_data, evaluation_data, load_sample_manifest(options.sample_manifest))
        model, label_map, initialization, loading = _initialize_model(options, tokenizer, token_hash)
        device = _device(options.device)
        model.to(device)
        generator = torch.Generator().manual_seed(options.seed)
        train_loader = DataLoader(train_data, batch_size=options.batch_size, shuffle=True,
                                  collate_fn=list, num_workers=0, generator=generator)
        eval_loader = DataLoader(evaluation_data, batch_size=options.batch_size, shuffle=False,
                                 collate_fn=list, num_workers=0)
        total_steps = options.max_steps or options.epochs * len(train_loader)
        warmup_steps = math.ceil(total_steps * options.warmup_ratio)
        model.config.ctdna_bert_warmup_steps = warmup_steps
        decay, no_decay = [], []
        for name, parameter in model.named_parameters():
            (no_decay if name.endswith("bias") or "LayerNorm.weight" in name else decay).append(parameter)
        optimizer = torch.optim.AdamW([
            {"params": decay, "weight_decay": options.weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ], lr=options.learning_rate)
        scheduler = get_linear_schedule_with_warmup(
            optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps,
        )
        settings = {key: str(value) if isinstance(value, Path) else value for key, value in asdict(options).items()}
        manifest = {
            "schema_version": 1, "status": "running", "started_at": utc_now(), "settings": settings,
            "software": {"torch": torch.__version__, "transformers": transformers.__version__},
            "model_class": type(model).__name__, "objective": model.config.ctdna_bert_objective,
            "auxiliary_features": False, "label2id": label_map, "tokenizer": token_hash,
            "initialization_checkpoint": initialization, "initialization_loading": loading,
            "train_dataset": fingerprint_path(options.train_dataset),
            "eval_dataset": fingerprint_path(options.eval_dataset),
            "sample_manifest": fingerprint_path(options.sample_manifest), "partition_validation": partitions,
            "checkpoint_selection": options.checkpoint_selection,
            "checkpoint_selection_uses_eval_loss": options.checkpoint_selection == "lowest-eval-loss",
            "evaluation_performed": True, "max_grad_norm": options.max_grad_norm,
            "warmup_steps": warmup_steps, "warmup_rounding": "ceil",
            "masking_policy": options.masking_policy if options.stage == "mlm" else None,
            "evaluation_masking": ("fixed seeded 15% Bernoulli masking with " + options.masking_policy
                                   if options.stage == "mlm" else None),
            "history": [],
        }
        output.mkdir(parents=True, exist_ok=False)
        write_manifest(output / "run_manifest.json", manifest)
        step = 0
        epoch = 0
        last_evaluation = -1
        best_loss = math.inf
        best_checkpoint = None
        best_fingerprint = None
        selected_eval_loss = None
        skipped = 0
        masker = MlmMasker(tokenizer, options.seed + 1, options.masking_policy) if options.stage == "mlm" else None

        def evaluate_and_save():
            nonlocal best_loss, best_checkpoint, best_fingerprint, last_evaluation, selected_eval_loss
            value, observations = _evaluate(model, eval_loader, options, tokenizer, device)
            manifest["history"].append({"step": step, "eval_loss": value, "loss_denominator": observations})
            last_evaluation = step
            improved = value < best_loss
            best_loss = min(best_loss, value)
            if improved or options.checkpoint_selection == "last":
                best_checkpoint, best_fingerprint = _save_checkpoint(model, tokenizer, output, step, value, token_hash)
                selected_eval_loss = value
            manifest.update(best_eval_loss=best_loss, selected_checkpoint_eval_loss=selected_eval_loss,
                            best_checkpoint=str(best_checkpoint), checkpoint=best_fingerprint)
            write_manifest(output / "run_manifest.json", manifest)

        try:
            while ((options.max_steps is not None and step < options.max_steps)
                   or (options.max_steps is None and epoch < options.epochs)):
                epoch += 1
                before_epoch = step
                model.train()
                for rows in train_loader:
                    batch = tensorize_batch(rows, model.config, require_labels=options.stage != "mlm")
                    if masker is not None:
                        batch, masked_count = masker(batch)
                        if masked_count == 0:
                            skipped += 1
                            continue
                    batch = {name: value.to(device) for name, value in batch.items()}
                    optimizer.zero_grad(set_to_none=True)
                    with _autocast(options, device):
                        loss = model(**batch).loss
                    if not torch.isfinite(loss):
                        raise RuntimeError("Training loss is not finite")
                    loss.backward()
                    if options.max_grad_norm > 0:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), options.max_grad_norm, error_if_nonfinite=True)
                    optimizer.step()
                    scheduler.step()
                    step += 1
                    if options.eval_steps and step % options.eval_steps == 0:
                        evaluate_and_save()
                    if options.max_steps is not None and step >= options.max_steps:
                        break
                if step == before_epoch:
                    raise ValueError("No optimization step was possible in an epoch; provide more eligible MLM tokens")
                if options.eval_steps == 0 and last_evaluation != step:
                    evaluate_and_save()
            if last_evaluation != step:
                evaluate_and_save()
            manifest.update(
                status="complete", finished_at=utc_now(), optimizer_steps=step, epochs_started=epoch,
                skipped_unmasked_batches=skipped, best_eval_loss=best_loss,
                selected_checkpoint_eval_loss=selected_eval_loss,
                best_checkpoint=str(best_checkpoint), checkpoint=best_fingerprint,
            )
            write_manifest(output / "run_manifest.json", manifest)
            return manifest
        except BaseException as exc:
            manifest.update(status="interrupted" if isinstance(exc, (KeyboardInterrupt, SystemExit)) else "failed",
                            finished_at=utc_now(), error=str(exc), optimizer_steps=step, epochs_started=epoch)
            write_manifest(output / "run_manifest.json", manifest)
            raise
    finally:
        train_data.close()
        if evaluation_data is not None:
            evaluation_data.close()
