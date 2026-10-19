import unittest

from ctdna_bert.methylation.subword import load_read_tokenizer
from ctdna_bert.methylation.tokens import ReadTokenizationConfig, tokenize_methylated_read


class MethylationTokenTests(unittest.TestCase):
    def test_trained_bpe_has_4098_entries_and_stable_control_and_methylation_ids(self):
        tokenizer = load_read_tokenizer()
        self.assertEqual(len(tokenizer.vocabulary), 4098)
        self.assertEqual(tokenizer.vocabulary['MG'], 4096)
        self.assertEqual(tokenizer.vocabulary['GM'], 4097)
        self.assertEqual(tokenizer.control_ids, {'unk': 0, 'cls': 1, 'sep': 2, 'pad': 3, 'mask': 4})

    def test_methylation_is_marked_before_negative_strand_orientation(self):
        positive = tokenize_methylated_read('ACGTCGAA', '01001000', 'GTCGAA', '+')
        negative = tokenize_methylated_read('ACGTCGAA', '01001000', 'ACGTCG', '-')
        self.assertEqual(positive.oriented_body, 'AMGTMGAA')
        self.assertEqual(negative.oriented_body, 'AAGMTGMA')
        self.assertEqual(negative.oriented_body.count('M'), 2)
        self.assertIn('GM', negative.tokens)
        self.assertEqual(negative.oriented_terminal, 'GCTGCA')
        self.assertEqual(positive.tokens[0], '[CLS]')
        self.assertEqual(positive.tokens[-1], '[SEP]')

    def test_full_terminal_segment_survives_76_base_and_long_read_truncation(self):
        tokenizer = load_read_tokenizer()
        for sequence, max_length in [('ACGT'*19, 64), ('ACGT'*100, 12)]:
            with self.subTest(length=len(sequence), max_length=max_length):
                terminal = sequence[-6:]
                result = tokenize_methylated_read(sequence, '0'*len(sequence), terminal, '+',
                                                  ReadTokenizationConfig(max_length=max_length))
                terminal_ids = tokenizer.engine.encode(terminal, add_special_tokens=False).ids
                actual_terminal = [value for value, segment in zip(result.input_ids, result.token_type_ids) if segment]
                self.assertEqual(actual_terminal, terminal_ids + [tokenizer.control_ids['sep']])
                self.assertLessEqual(len(result.input_ids), max_length)
                self.assertEqual(result.input_ids[0], tokenizer.control_ids['cls'])
                self.assertEqual(result.token_type_ids[-1], 1)
        self.assertTrue(result.truncated)
        self.assertEqual(len(result.oriented_body), 200)

    def test_without_terminal_is_a_single_bert_segment(self):
        result = tokenize_methylated_read('ACGT', '0000', 'ACGT', '+',
                                          ReadTokenizationConfig(include_terminal_context=False))
        self.assertEqual(result.tokens[0], '[CLS]')
        self.assertEqual(result.tokens[-1], '[SEP]')
        self.assertEqual(sum(result.token_type_ids), 0)

    def test_tiny_max_length_cannot_silently_discard_terminal(self):
        with self.assertRaisesRegex(ValueError, 'too small'):
            tokenize_methylated_read('ACGT', '0000', 'ACGTAC', '+', ReadTokenizationConfig(max_length=3))
