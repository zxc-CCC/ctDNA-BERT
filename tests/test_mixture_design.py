import tempfile
import unittest
from pathlib import Path

from ctdna_bert.bam.mixing import compute_sampling_plan
from ctdna_bert.mixture import load_mixture_table, validate_mixture_rows

ROOT = Path(__file__).resolve().parents[1]


class MixtureDesignTests(unittest.TestCase):
    def test_loads_local_dirichlet_mixture_table_with_normalized_rows(self):
        table = load_mixture_table(ROOT / "resources" / "mixtures" / "dirichlet_normalized.csv")

        self.assertEqual(table.id_column, "celltype")
        self.assertEqual(table.sources, ["Liver", "Lung", "Colorectal", "Prostate", "Ovary", "Pancreas"])
        self.assertEqual(len(table.rows), 10)
        self.assertEqual(table.rows[0].mixture_id, "D1")
        self.assertAlmostEqual(table.rows[0].proportions["Liver"], 0.413)

        validate_mixture_rows(table.rows, tolerance=1e-6)

    def test_sampling_plan_converts_target_proportions_to_per_bam_subsample_fractions(self):
        plan = compute_sampling_plan(
            target_total_reads=30_000_000,
            proportions={"Liver": 0.25, "Lung": 0.75},
            read_counts={"Liver": 60_000_000, "Lung": 45_000_000},
        )

        self.assertEqual(plan.desired_reads, {"Liver": 7_500_000, "Lung": 22_500_000})
        self.assertAlmostEqual(plan.subsample_fractions["Liver"], 0.125)
        self.assertAlmostEqual(plan.subsample_fractions["Lung"], 0.5)
        self.assertEqual(plan.warnings, [])

    def test_sampling_plan_warns_when_requested_reads_exceed_available_reads(self):
        plan = compute_sampling_plan(
            target_total_reads=1_000,
            proportions={"rare": 0.8, "background": 0.2},
            read_counts={"rare": 400, "background": 10_000},
        )

        self.assertAlmostEqual(plan.subsample_fractions["rare"], 2.0)
        self.assertEqual(plan.warnings, ["rare requires 800 reads but only 400 are available"])

    def test_sampling_plan_preserves_total_when_rounding_and_allows_empty_zero_weight_source(self):
        plan = compute_sampling_plan(2, {"a": 1 / 3, "b": 1 / 3, "c": 1 / 3, "d": 0},
                                     {"a": 4, "b": 4, "c": 4, "d": 0})
        self.assertEqual(plan.desired_reads, {"a": 1, "b": 1, "c": 0, "d": 0})
        self.assertEqual(sum(plan.desired_reads.values()), 2)
        self.assertEqual(plan.subsample_fractions["d"], 0)

    def test_sampling_plan_rejects_nonfinite_negative_and_noninteger_inputs(self):
        for proportions in ({"a": float("nan"), "b": 1}, {"a": float("inf")}, {"a": -0.2, "b": 1.2}, {}):
            with self.subTest(proportions=proportions), self.assertRaises(ValueError):
                compute_sampling_plan(10, proportions, {"a": 100, "b": 100})
        for target, count in ((1.5, 100), (True, 100), (10, -1), (10, 1.5), (10, True), (10, 0)):
            with self.subTest(target=target, count=count), self.assertRaises(ValueError):
                compute_sampling_plan(target, {"a": 1}, {"a": count})

    def test_csv_loader_rejects_ambiguous_and_malformed_tables(self):
        cases = ["ID,a,a\nx,0.5,0.5\n", "ID,a\nx,1\nx,1\n", "ID,a\nx,nan\n",
                 "ID,a\nx,1,0\n", "ID,a\n", "ID,a\n,1\n", "ID,a,b\nx,0.1,0.2\n"]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "table.csv"
            for data in cases:
                with self.subTest(data=data):
                    path.write_text(data, encoding="utf-8")
                    with self.assertRaises(ValueError):
                        load_mixture_table(path)

    def test_both_bundled_mixture_tables_validate(self):
        for path in (ROOT / "resources" / "mixtures").glob("*.csv"):
            with self.subTest(path=path):
                validate_mixture_rows(load_mixture_table(path).rows)
