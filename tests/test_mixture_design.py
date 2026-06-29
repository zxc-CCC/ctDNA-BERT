from pathlib import Path
import unittest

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
