import hashlib
import io
import json
import shutil
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import torch
from packaging.version import Version
from transformers import BertConfig, BertForSequenceClassification

from ctdna_bert.inference.registration import main as registration_main
from ctdna_bert.inference.registration import register_checkpoint
from ctdna_bert.inference.scoring import load_classifier
from ctdna_bert.methylation.subword import default_tokenizer_path
from ctdna_bert.training.provenance import sha256_file


class CheckpointRegistrationTests(unittest.TestCase):
    # Match load_classifier's attention backend for bitwise prediction comparisons.
    def make_model(self, directory):
        torch.set_num_threads(1)
        config = BertConfig(vocab_size=4098, hidden_size=8, num_hidden_layers=1, num_attention_heads=2,
                            intermediate_size=16, max_position_embeddings=64, pad_token_id=3,
                            attn_implementation='eager',
                            id2label={0: 'class_A', 1: 'class_B'}, label2id={'class_A': 0, 'class_B': 1})
        model = BertForSequenceClassification(config).eval()
        model.save_pretrained(directory)
        return model

    def test_registration_preserves_weights_names_and_predictions_and_protects_original(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            source, output=root/'source', root/'registered'
            config=BertConfig(vocab_size=4098,hidden_size=8,num_hidden_layers=1,num_attention_heads=2,
                              intermediate_size=16,max_position_embeddings=64,pad_token_id=3,
                              attn_implementation='eager',
                              id2label={0:'Tissue',1:'HEP'},label2id={'Tissue':0,'HEP':1})
            model=BertForSequenceClassification(config).eval()
            model.save_pretrained(source)
            original_config=(source/'config.json').read_bytes()
            original_hash=sha256_file(source/'model.safetensors')
            report=register_checkpoint(source,output,tokenizer=default_tokenizer_path(),
                                       reference_config=source/'config.json')
            self.assertTrue(report['weight_bytes_unchanged'])
            self.assertEqual(sha256_file(output/'model.safetensors'),original_hash)
            self.assertEqual((source/'config.json').read_bytes(),original_config)
            restored=load_classifier(output)
            inputs={'input_ids':torch.tensor([[1,5,4096,2]]),'attention_mask':torch.ones(1,4,dtype=torch.long)}
            with torch.no_grad():
                torch.testing.assert_close(model(**inputs).logits,restored(**inputs).logits,rtol=0,atol=0)
            self.assertEqual(restored.config.label2id,{'Tissue':0,'HEP':1})
            self.assertEqual(len(restored.config.ctdna_bert_tokenizer_sha256),64)
            with self.assertRaises(FileExistsError):
                register_checkpoint(source,output)
            wrong=json.loads(original_config)
            wrong['hidden_size']=16
            (root/'wrong.json').write_text(json.dumps(wrong))
            with self.assertRaisesRegex(ValueError,'reference configuration'):
                register_checkpoint(source,root/'invalid',reference_config=root/'wrong.json')
            self.assertFalse((root/'invalid').exists())

    def test_cli_selects_exact_weight_file_and_external_config_without_changing_predictions(self):
        with tempfile.TemporaryDirectory(prefix='ctdna model selection ') as directory:
            root = Path(directory)
            source = root / 'source'
            model = self.make_model(source)
            selected = root / 'my selected model.safetensors'
            configuration = root / 'my saved configuration.json'
            shutil.copyfile(source / 'model.safetensors', selected)
            shutil.copyfile(source / 'config.json', configuration)
            # A different file beside the selected file must never be used instead.
            (root / 'model.safetensors').write_bytes(b'not the selected weights')
            original_config = configuration.read_bytes()
            original_hash = sha256_file(selected)
            output = root / 'registered'
            with redirect_stdout(io.StringIO()) as stream:
                registration_main(['--checkpoint', str(selected), '--config', str(configuration),
                                   '--tokenizer', str(default_tokenizer_path()), '--output-dir', str(output)])
            report = json.loads(stream.getvalue())
            self.assertEqual(report['input_format'], 'weight_file')
            self.assertEqual(report['weight_file_mapping'], {str(selected.resolve()): 'model.safetensors'})
            self.assertEqual(report['original_checkpoint']['config_path'], str(configuration.resolve()))
            self.assertEqual(sha256_file(output / 'model.safetensors'), original_hash)
            self.assertEqual(sha256_file(selected), original_hash)
            self.assertEqual(configuration.read_bytes(), original_config)
            restored = load_classifier(output)
            inputs = {'input_ids': torch.tensor([[1, 5, 4096, 2]]),
                      'attention_mask': torch.ones(1, 4, dtype=torch.long)}
            with torch.no_grad():
                torch.testing.assert_close(model(**inputs).logits, restored(**inputs).logits, rtol=0, atol=0)
            self.assertEqual(restored.config.label2id, {'class_A': 0, 'class_B': 1})

    def test_single_weight_files_use_adjacent_config_and_preserve_safetensors_or_bin_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / 'source'
            model = self.make_model(source)
            for extension, canonical in [('.safetensors', 'model.safetensors'), ('.bin', 'pytorch_model.bin')]:
                with self.subTest(extension=extension):
                    selected = source / ('user_chosen_weights' + extension)
                    if extension == '.bin':
                        torch.save(model.state_dict(), selected)
                    else:
                        shutil.copyfile(source / canonical, selected)
                    output = root / ('registered' + extension)
                    if extension == '.bin' and Version(torch.__version__) < Version('2.6'):
                        with self.assertRaisesRegex(ValueError, r'\.bin weights require torch >=2.6'):
                            register_checkpoint(selected, output, tokenizer=default_tokenizer_path())
                        self.assertFalse(output.exists())
                        continue
                    report = register_checkpoint(selected, output, tokenizer=default_tokenizer_path())
                    self.assertEqual(report['input_format'], 'weight_file')
                    self.assertEqual(sha256_file(output / canonical), sha256_file(selected))
                    self.assertEqual(report['label2id'], {'class_A': 0, 'class_B': 1})
                    self.assertFalse(report['training_performed'])
                    restored = load_classifier(output)
                    inputs = {'input_ids': torch.tensor([[1, 5, 4096, 2]]),
                              'attention_mask': torch.ones(1, 4, dtype=torch.long)}
                    with torch.no_grad():
                        torch.testing.assert_close(model(**inputs).logits, restored(**inputs).logits, rtol=0, atol=0)

    def test_bin_only_directory_and_file_are_rejected_before_copy_under_torch_2_5(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / 'source'
            model = self.make_model(source)
            model.save_pretrained(source, safe_serialization=False)
            (source / 'model.safetensors').unlink(missing_ok=True)
            for index, selected in enumerate((source, source / 'pytorch_model.bin')):
                output = root / f'registered_{index}'
                with patch('ctdna_bert.inference.checkpoints.package_version', return_value='2.5.1'):
                    with self.subTest(input=selected), self.assertRaisesRegex(ValueError, 'torch >=2.6'):
                        register_checkpoint(selected, output, tokenizer=default_tokenizer_path())
                self.assertFalse(output.exists())

    def test_initialization_reference_preserves_hash_and_step(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / 'source'
            self.make_model(source)
            raw_reference = '/models/mlm/checkpoint-1200'
            configuration = json.loads((source / 'config.json').read_text())
            configuration['_name_or_path'] = raw_reference
            (source / 'config.json').write_text(json.dumps(configuration))
            original = (source / 'config.json').read_bytes()
            registered = root / 'registered'
            report = register_checkpoint(source, registered, tokenizer=default_tokenizer_path())
            reference = report['initialization_reference']
            self.assertTrue(reference['recorded'])
            self.assertEqual(reference['reference_sha256'], hashlib.sha256(raw_reference.encode()).hexdigest())
            self.assertEqual(reference['checkpoint_step'], 1200)
            self.assertIsNone(reference['training_stage'])
            copied_config = json.loads((registered / 'config.json').read_text())
            self.assertNotIn('_name_or_path', copied_config)
            self.assertEqual(copied_config['ctdna_bert_initialization_reference'], reference)
            for path in (registered / 'config.json', registered / 'registration_manifest.json'):
                self.assertNotIn(raw_reference, path.read_text())
            self.assertEqual((source / 'config.json').read_bytes(), original)
            second = register_checkpoint(registered, root / 'registered_again', tokenizer=default_tokenizer_path())
            self.assertEqual(second['initialization_reference'], reference)

    def test_invalid_model_selection_is_rejected_before_creating_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / 'source'
            self.make_model(source)
            unsupported, unconfigured, shard = root / 'weights.zip', root / 'weights.bin', root / 'model-00001-of-00002.safetensors'
            for path in (unsupported, unconfigured, shard):
                path.write_bytes(b'weights')
            cases = [(root / 'missing', None, 'existing'), (unsupported, None, 'safetensors'),
                     (unconfigured, None, '--config'), (shard, None, 'shard'),
                     (source, source / 'config.json', 'only for a single weight file')]
            for index, (selected, configuration, error) in enumerate(cases):
                with self.subTest(input=selected), self.assertRaisesRegex(ValueError, error):
                    register_checkpoint(selected, root / f'failed_{index}', config=configuration)
                self.assertFalse((root / f'failed_{index}').exists())
            selected = source / 'model.safetensors'
            (source / 'model.safetensors.index.json').write_text(json.dumps({'weight_map': {'some.key': selected.name}}))
            with self.assertRaisesRegex(ValueError, 'shard index'):
                register_checkpoint(selected, root / 'indexed_file')
            self.assertFalse((root / 'indexed_file').exists())

    def test_configuration_without_saved_class_names_is_not_relabelled_automatically(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / 'source'
            self.make_model(source)
            original = json.loads((source / 'config.json').read_text())
            for state in ('missing', 'empty'):
                config = dict(original)
                for key in ('label2id', 'id2label'):
                    config.pop(key) if state == 'missing' else config.update({key: {}})
                (source / 'config.json').write_text(json.dumps(config))
                with self.subTest(state=state), self.assertRaisesRegex(ValueError, 'original label2id and id2label'):
                    register_checkpoint(source, root / 'registered')
                self.assertFalse((root / 'registered').exists())
