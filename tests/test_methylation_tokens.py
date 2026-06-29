import unittest

from ctdna_bert.methylation.tokens import ReadTokenizationConfig, tokenize_methylated_read


class MethylationTokenTests(unittest.TestCase):
    def test_tokenizer_replaces_methylated_cpg_cytosines_with_mg_tokens(self):
        config = ReadTokenizationConfig(max_length=12, include_terminal_context=True)

        encoded = tokenize_methylated_read(
            sequence="ACGTCGAA",
            methylation="01001000",
            end_sequence="CCAG",
            strand="+",
            config=config,
        )

        self.assertEqual(encoded.tokens, ["A", "MG", "G", "T", "MG", "G", "A", "A", "[SEP]", "C", "C", "A"])
        self.assertTrue(encoded.truncated)


    def test_tokenizer_reverses_sequence_and_end_context_on_minus_strand(self):
        config = ReadTokenizationConfig(max_length=16, include_terminal_context=True)

        encoded = tokenize_methylated_read(
            sequence="ACGTCG",
            methylation="000000",
            end_sequence="TTTA",
            strand="-",
            config=config,
        )

        self.assertEqual(encoded.tokens[:6], ["G", "C", "T", "G", "C", "A"])
        self.assertEqual(encoded.tokens[-4:], ["A", "T", "T", "T"])
