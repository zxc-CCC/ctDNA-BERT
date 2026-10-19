import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ctdna_bert.bam.execution import (
    BamSource,
    MixConfig,
    Samtools,
    build_mix_plan,
    execute_mix_plan,
    output_paths,
)

ROOT = Path(__file__).resolve().parents[1]
HAS_PYSAM = importlib.util.find_spec("pysam") is not None


class MixingArgumentTests(unittest.TestCase):
    def test_rejects_invalid_resources_and_unsafe_prefixes(self):
        for options in ({"prefix": "../bad"}, {"replicates": 0}, {"threads": 0}, {"seed": -1},
                        {"target_total_reads": 0}, {"exclude_flags": 0}, {"sort_memory": "0M"},
                        {"seed": 2**31 - 1}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                MixConfig(**{"prefix": "test", "output_dir": Path("out"), **options}).validate(2)

    def test_input_free_dry_run_and_help_work_without_samtools(self):
        for argument in ("--help", "--dry-run"):
            result = subprocess.run([sys.executable, str(ROOT / "pipelines/00_mix_bams.py"), argument],
                                    cwd=tempfile.gettempdir(), capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            if argument == "--dry-run":
                self.assertFalse(json.loads(result.stdout)["inputs_checked"])

    def test_cli_rejects_bad_proportions_before_looking_for_samtools(self):
        result = subprocess.run([
            sys.executable, str(ROOT / "pipelines/00_mix_bams.py"), "--dry-run", "--samtools", "/no/samtools",
            "--source", "a", "nan", "a.bam", "--source", "b", "1", "b.bam",
        ], capture_output=True, text=True)
        self.assertEqual(result.returncode, 2)
        self.assertIn("finite", result.stderr)


@unittest.skipUnless(HAS_PYSAM, "pysam is required for real BAM integration tests")
class BamMixingIntegrationTests(unittest.TestCase):
    """Exercise actual BAM operations through pysam's bundled samtools dispatcher.

    The temporary executable only adapts command invocation; counting, sampling,
    sorting, merging, integrity checks and indexing run the real samtools code.
    """

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="ctdna mix ")
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        self.samtools_path = self.directory / "samtools"
        self.samtools_path.write_text(
            f"#!{sys.executable}\n"
            "import sys, pysam\n"
            "command = 'version' if sys.argv[1] == '--version' else sys.argv[1]\n"
            "try:\n"
            "    options = {'catch_stdout': False} if command == 'view' and '-o' in sys.argv else {}\n"
            "    result = getattr(pysam.samtools, command)(*sys.argv[2:], **options)\n"
            "    if isinstance(result, bytes): sys.stdout.buffer.write(result)\n"
            "    elif result: sys.stdout.write(result)\n"
            "except pysam.SamtoolsError as exc:\n"
            "    sys.stderr.write(str(exc))\n"
            "    sys.exit(1)\n",
            encoding="utf-8",
        )
        self.samtools_path.chmod(0o755)
        self.sources = []
        for name in ("tumor", "normal"):
            path = self.directory / f"{name} reads.bam"
            self._write_bam(path, name)
            self.sources.append(BamSource(name, 0.5, path))
        self.config = MixConfig("mixed", self.directory / "mixed outputs", target_total_reads=120, threads=2)

    @staticmethod
    def _write_bam(path, name, length=100_000, md5=None):
        import pysam
        sequence = {"SN": "chr1", "LN": length}
        if md5:
            sequence["M5"] = md5
        header = {"HD": {"VN": "1.6", "SO": "unsorted"}, "SQ": [sequence],
                  "RG": [{"ID": "library", "SM": name}]}
        with pysam.AlignmentFile(str(path), "wb", header=header) as bam:
            for index in reversed(range(60)):
                for mate in (0, 1):
                    read = pysam.AlignedSegment()
                    read.query_name = f"{name}_{index}"
                    read.query_sequence = "ACGTACGTAC"
                    read.flag = 99 if mate == 0 else 147
                    read.reference_id = 0
                    read.reference_start = 20 * index + mate * 10
                    read.mapping_quality = 60
                    read.cigar = [(0, 10)]
                    read.next_reference_id = 0
                    read.next_reference_start = 20 * index + (1 - mate) * 10
                    read.template_length = 20 if mate == 0 else -20
                    read.set_tag("RG", "library")
                    read.set_tag("XM", ".Z........")
                    bam.write(read)
            for suffix, flag in (("secondary", 256), ("supplementary", 2048), ("unmapped", 4)):
                read = pysam.AlignedSegment()
                read.query_name = f"{name}_{suffix}"
                read.query_sequence = "ACGTACGTAC"
                read.flag = flag
                if flag != 4:
                    read.reference_id = 0
                    read.reference_start = 2000
                    read.cigar = [(0, 10)]
                    read.set_tag("XM", ".Z........")
                bam.write(read)

    def _tool(self):
        return Samtools(str(self.samtools_path))

    @unittest.skipUnless(shutil.which("samtools"), "external samtools is not on PATH")
    def test_external_samtools_executes_the_production_command_path(self):
        from dataclasses import replace

        config = replace(self.config, prefix="external", exclude_flags=0x904)
        tool = Samtools()
        plan = build_mix_plan(self.sources, config, tool)
        manifest = json.loads(execute_mix_plan(plan, config, tool)[0].read_text())
        reads = self._read_output(Path(manifest["output_bam"]))
        self.assertEqual(len(reads), manifest["actual_total_reads"])
        self.assertTrue(all(not read.is_secondary and not read.is_supplementary for read in reads))

    def _read_output(self, path):
        import pysam
        with pysam.AlignmentFile(str(path), "rb") as bam:
            self.assertTrue(bam.has_index())
            reads = list(bam)
            self.assertEqual(bam.header.to_dict()["HD"]["SO"], "coordinate")
        self.assertEqual([read.reference_start for read in reads], sorted(read.reference_start for read in reads))
        self.assertTrue(all(not read.is_unmapped for read in reads))
        return reads

    def test_real_subsampling_preserves_mates_and_records_actual_counts_without_input_indexes(self):
        tool = self._tool()
        plan = build_mix_plan(self.sources, self.config, tool)
        self.assertEqual([source["available_reads"] for source in plan["sources"]], [122, 122])
        manifests = execute_mix_plan(plan, self.config, tool)
        manifest = json.loads(manifests[0].read_text())
        reads = self._read_output(Path(manifest["output_bam"]))
        self.assertEqual(manifest["actual_total_reads"], len(reads))
        self.assertEqual(sum(source["actual_reads"] for source in manifest["sources"]), len(reads))
        self.assertFalse(manifest["exact_total"])
        by_name = {}
        for read in reads:
            if not read.is_secondary and not read.is_supplementary:
                by_name.setdefault(read.query_name, []).append(read)
                self.assertEqual(read.get_tag("XM"), ".Z........")
        self.assertTrue(by_name)
        self.assertTrue(all(len(mates) == 2 for mates in by_name.values()))
        self.assertFalse(any(self.config.output_dir.glob(".*.mix.lock")))
        self.assertFalse(any(path.is_dir() for path in self.config.output_dir.iterdir()))
        self.assertTrue(all(not Path(f"{source.path}.bai").exists() for source in self.sources))

    def test_fixed_seed_reproduces_read_selection_and_refuses_existing_outputs(self):
        from dataclasses import replace
        selections = []
        for prefix in ("first", "second"):
            config = replace(self.config, prefix=prefix)
            tool = self._tool()
            manifest_path = execute_mix_plan(build_mix_plan(self.sources, config, tool), config, tool)[0]
            manifest = json.loads(manifest_path.read_text())
            selections.append(sorted((read.query_name, read.flag) for read in self._read_output(Path(manifest["output_bam"]))))
        self.assertEqual(selections[0], selections[1])
        tool = self._tool()
        with self.assertRaises(FileExistsError):
            execute_mix_plan(build_mix_plan(self.sources, config, tool), config, tool)

    def test_primary_filter_is_consistent_and_zero_weight_source_is_skipped(self):
        from dataclasses import replace
        sources = [BamSource("tumor", 1, self.sources[0].path), BamSource("normal", 0, self.sources[1].path)]
        config = replace(self.config, target_total_reads=120, exclude_flags=0x904)
        tool = self._tool()
        plan = build_mix_plan(sources, config, tool)
        self.assertEqual([source["available_reads"] for source in plan["sources"]], [120, 120])
        manifest = json.loads(execute_mix_plan(plan, config, tool)[0].read_text())
        self.assertEqual([source["actual_reads"] for source in manifest["sources"]], [120, 0])
        self.assertEqual(len(self._read_output(Path(manifest["output_bam"]))), 120)

    def test_insufficient_reads_and_duplicate_input_files_are_rejected(self):
        from dataclasses import replace
        tool = self._tool()
        config = replace(self.config, target_total_reads=1000)
        plan = build_mix_plan(self.sources, config, tool)
        self.assertTrue(plan["warnings"])
        with self.assertRaisesRegex(ValueError, "Cannot subsample"):
            execute_mix_plan(plan, config, tool)
        self.assertFalse(config.output_dir.exists())
        aliases = [self.sources[0], BamSource("alias", 0.5, self.sources[0].path)]
        with self.assertRaisesRegex(ValueError, "same input BAM"):
            build_mix_plan(aliases, self.config, self._tool())

    def test_reference_mismatch_is_rejected(self):
        self._write_bam(self.sources[1].path, "normal", length=200_000)
        with self.assertRaisesRegex(ValueError, "Reference names, lengths or ordering"):
            build_mix_plan(self.sources, self.config, self._tool())

    def test_later_reference_checksums_conflict_even_if_first_input_has_none(self):
        third = self.directory / "third.bam"
        self._write_bam(self.sources[1].path, "normal", md5="a" * 32)
        self._write_bam(third, "third", md5="b" * 32)
        sources = [BamSource("first", 1 / 3, self.sources[0].path),
                   BamSource("second", 1 / 3, self.sources[1].path), BamSource("third", 1 / 3, third)]
        with self.assertRaisesRegex(ValueError, "Reference M5 checksums differ"):
            build_mix_plan(sources, self.config, self._tool())

    def test_interrupt_cleans_output_and_keeps_a_failure_record(self):
        tool = self._tool()
        plan = build_mix_plan(self.sources, self.config, tool)
        run = tool.run
        def interrupt_sort(*arguments):
            if arguments[0] == "sort":
                raise KeyboardInterrupt()
            return run(*arguments)
        with patch.object(tool, "run", side_effect=interrupt_sort), self.assertRaises(KeyboardInterrupt):
            execute_mix_plan(plan, self.config, tool)
        self.assertTrue(all(not path.exists() for path in output_paths(self.config, 1)))
        reports = list(self.config.output_dir.glob("*.failed.*.json"))
        self.assertEqual(len(reports), 1)
        self.assertEqual(json.loads(reports[0].read_text())["error_type"], "KeyboardInterrupt")
        self.assertFalse(any(path.is_dir() or path.name.endswith(".lock") for path in self.config.output_dir.iterdir()))

    def test_later_replicate_failure_keeps_completed_replicates(self):
        from dataclasses import replace
        config = replace(self.config, replicates=2)
        tool = self._tool()
        plan = build_mix_plan(self.sources, config, tool)
        run = tool.run
        indexes = 0
        def fail_second_index(*arguments):
            nonlocal indexes
            if arguments[0] == "index":
                indexes += 1
                if indexes == 2:
                    raise RuntimeError("second replicate failed")
            return run(*arguments)
        with patch.object(tool, "run", side_effect=fail_second_index), self.assertRaisesRegex(RuntimeError, "second replicate"):
            execute_mix_plan(plan, config, tool)
        self.assertTrue(all(path.exists() for path in output_paths(config, 1)))
        self.assertTrue(all(not path.exists() for path in output_paths(config, 2)))
        failure = json.loads(next(config.output_dir.glob("*.failed.*.json")).read_text())
        self.assertEqual(failure["completed_manifests"], [str(output_paths(config, 1)[2])])

    def test_index_failure_publishes_no_partial_bam_and_records_failure(self):
        tool = self._tool()
        plan = build_mix_plan(self.sources, self.config, tool)
        run = tool.run
        def fail_index(*arguments):
            if arguments[0] == "index":
                raise RuntimeError("injected index failure")
            return run(*arguments)
        with patch.object(tool, "run", side_effect=fail_index), self.assertRaisesRegex(RuntimeError, "injected"):
            execute_mix_plan(plan, self.config, tool)
        self.assertTrue(all(not path.exists() for path in output_paths(self.config, 1)))
        reports = list(self.config.output_dir.glob("*.failed.*.json"))
        self.assertEqual(len(reports), 1)
        self.assertEqual(json.loads(reports[0].read_text())["status"], "failed")
        self.assertFalse(any(path.is_dir() for path in self.config.output_dir.iterdir()))

    def test_legacy_shell_interface_accepts_paths_with_spaces(self):
        result = subprocess.run([
            "bash", str(ROOT / "scripts/downSampleBamMix_target_total_3KMreads.sh"),
            "legacy", "1", str(self.directory / "legacy output"), "0.5", str(self.sources[0].path),
            "0.5", str(self.sources[1].path), "--target-total-reads", "120", "--samtools", str(self.samtools_path),
        ], env={**os.environ, "PYTHON": sys.executable}, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["status"], "complete")


if __name__ == "__main__":
    unittest.main()
