"""Register a user-selected local model directory or weight file with its tokenizer."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
from pathlib import Path

from ctdna_bert.inference.checkpoints import select_checkpoint, validate_weight_runtime
from ctdna_bert.methylation.subword import default_tokenizer_path
from ctdna_bert.training.provenance import checkpoint_fingerprint, sha256_file, tokenizer_fingerprint

STRUCTURE_FIELDS = (
    'model_type', 'architectures', 'vocab_size', 'hidden_size', 'num_hidden_layers', 'num_attention_heads',
    'intermediate_size', 'max_position_embeddings', 'type_vocab_size', 'pad_token_id',
    'position_embedding_type', 'id2label', 'label2id',
)


def initialization_reference(configuration):
    """Store an initialization-reference hash and any recorded checkpoint step."""
    original = configuration.pop('_name_or_path', None)
    if isinstance(original, str) and original:
        match = re.search(r'(?:^|[/\\])checkpoint-(\d+)[/\\]?$', original)
        reference = {'recorded': True, 'source_field': 'config._name_or_path',
                     'reference_sha256': hashlib.sha256(original.encode('utf-8')).hexdigest(),
                     'checkpoint_step': int(match.group(1)) if match else None,
                     'training_stage': None}
    else:
        reference = configuration.get('ctdna_bert_initialization_reference')
        if not isinstance(reference, dict):
            reference = {'recorded': False, 'source_field': None, 'reference_sha256': None,
                         'checkpoint_step': None, 'training_stage': None}
    configuration['ctdna_bert_initialization_reference'] = reference
    return reference


def register_checkpoint(checkpoint, output_dir, *, tokenizer=None, reference_config=None, config=None):
    output = Path(output_dir).expanduser().resolve()
    if os.path.lexists(output):
        raise FileExistsError(f'Refusing to overwrite {output}')
    selected = select_checkpoint(checkpoint, config=config)
    tokenizer = Path(tokenizer).expanduser().resolve() if tokenizer else default_tokenizer_path()
    source = selected.fingerprint()
    configuration = json.loads(selected.config.read_text(encoding='utf-8'))
    if not isinstance(configuration, dict):
        raise ValueError('The saved model configuration must be a JSON object')
    if configuration.get('model_type') != 'bert' or configuration.get('architectures') != ['BertForSequenceClassification']:
        raise ValueError('A complete standard BERT sequence-classification checkpoint is required')
    if any(not isinstance(configuration.get(key), dict) or not configuration[key] for key in ('label2id', 'id2label')):
        raise ValueError('The saved model configuration must include its original label2id and id2label mappings')
    if reference_config is not None:
        expected = json.loads(Path(reference_config).expanduser().read_text(encoding='utf-8'))
        if not isinstance(expected, dict):
            raise ValueError('The optional reference configuration must be a JSON object')
        mismatched = [key for key in STRUCTURE_FIELDS if configuration.get(key) != expected.get(key)]
        if mismatched:
            raise ValueError(f'Checkpoint does not match the requested reference configuration: {mismatched}')
    identity = tokenizer_fingerprint(tokenizer)
    from transformers import BertConfig

    from ctdna_bert.inference.scoring import class_index
    from ctdna_bert.training.provenance import load_local_tokenizer
    model_config = BertConfig.from_dict(configuration)
    class_index(model_config, next(iter(model_config.label2id)))
    tokenizer_object = load_local_tokenizer(tokenizer)
    if model_config.vocab_size != len(tokenizer_object) or model_config.pad_token_id != tokenizer_object.pad_token_id:
        raise ValueError('Checkpoint and tokenizer vocabularies or padding IDs do not match')
    existing = configuration.get('ctdna_bert_tokenizer_sha256')
    if existing is not None and existing != identity['sha256']:
        raise ValueError('The checkpoint already declares a different tokenizer fingerprint')
    output.parent.mkdir(parents=True, exist_ok=True)
    output.mkdir()
    copied = []
    try:
        # Copies preserve independence from mutable source files. Weight bytes
        # are verified below, and no tensor is deserialized or reserialized.
        for item, name in selected.weights:
            shutil.copyfile(item, output/name)
            copied.append((item, name))
        origin = initialization_reference(configuration)
        configuration['ctdna_bert_tokenizer_sha256'] = identity['sha256']
        configuration['ctdna_bert_registered_original_checkpoint_sha256'] = source['sha256']
        (output/'config.json').write_text(json.dumps(configuration, indent=2, sort_keys=True)+'\n')
        for item in tokenizer.iterdir():
            if item.is_file() and (item.name.startswith('tokenizer') or item.name == 'special_tokens_map.json'
                                  or item.suffix in {'.model', '.vocab'}):
                shutil.copyfile(item, output/item.name)
        for original, name in copied:
            if sha256_file(output/name) != sha256_file(original):
                raise RuntimeError(f'Weight copy verification failed: {name}')
        if selected.fingerprint()['sha256'] != source['sha256']:
            raise RuntimeError('The original checkpoint changed during registration')
        payload = {'status': 'complete', 'original_checkpoint': source,
                   'initialization_reference': origin,
                   'load_weight_format': validate_weight_runtime(selected.path),
                   'input_format': 'directory' if selected.path.is_dir() else 'weight_file',
                   'weight_file_mapping': {str(original): name for original, name in copied},
                   'registered_checkpoint': checkpoint_fingerprint(output), 'tokenizer': identity,
                   'weight_bytes_unchanged': True, 'training_performed': False,
                   'label2id': configuration['label2id']}
        (output/'registration_manifest.json').write_text(json.dumps(payload, indent=2, sort_keys=True)+'\n')
    except BaseException:
        shutil.rmtree(output)
        raise
    return payload


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path,
                        help='Required local model directory, or one complete .safetensors/.bin weight file; no default.')
    parser.add_argument('--config', type=Path,
                        help='Saved model configuration for a single weight file; otherwise uses adjacent config.json.')
    parser.add_argument('--tokenizer', type=Path, help='Matching tokenizer directory; defaults to the bundled tokenizer.')
    parser.add_argument('--reference-config', type=Path,
                        help='Optional user-selected configuration for exact structure/class-map comparison.')
    parser.add_argument('--output-dir', type=Path, help='New registered model directory, suitable for score and attention.')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args(argv)
    if args.dry_run:
        print(json.dumps({'key': '00_register_checkpoint', 'status': 'not_executed', 'inputs_checked': False,
                          'required_inputs': ['--checkpoint', '--output-dir'],
                          'parameters': {key: str(value) if isinstance(value, Path) else value
                                         for key, value in vars(args).items()}}, indent=2))
        return
    if not args.checkpoint or not args.output_dir:
        parser.error('Supply --checkpoint and --output-dir')
    try:
        print(json.dumps(register_checkpoint(args.checkpoint, args.output_dir, tokenizer=args.tokenizer,
                                              reference_config=args.reference_config, config=args.config), indent=2))
    except (ValueError, TypeError, OSError, RuntimeError, ImportError) as exc:
        parser.exit(2, f'error: {exc}\n')
