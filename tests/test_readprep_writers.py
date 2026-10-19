import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from ctdna_bert.readprep import arrow
from ctdna_bert.readprep.arrow import ArrowDatasetWriter, HuggingFaceDatasetWriter, build_dataset_manifest
from ctdna_bert.readprep.builders import encode_records, iter_encode_records, iter_records_from_csv, records_from_csv


def example_row(index):
    return {
        "read_id": f"read-{index}", "sample_id": "sample-A", "seqnames": "chr1", "group": "Tumor", "labels": 1,
    }


class ReadprepIteratorTests(unittest.TestCase):
    def test_csv_and_encoder_iterator_helpers_preserve_list_api_without_eager_reads(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / "reads.csv"
            csv_path.write_text(
                "read_id,chrom,start,end,sequence,methylation,group\n"
                "r1,chr1,10,14,ACGA,0100,Tumor\n"
                "r2,chr1,20,24,CGAC,1000,Tumor\n", encoding="utf-8",
            )
            loaded = records_from_csv(csv_path, sample_id="sample-A")
            self.assertEqual(loaded, list(iter_records_from_csv(csv_path, sample_id="sample-A")))
            seen = []

            def records():
                for record in loaded:
                    seen.append(record.read_id)
                    yield record

            rows = iter_encode_records(records(), max_length=8, label_to_id={"Tumor": 1})
            self.assertEqual(seen, [])
            first = next(rows)
            self.assertEqual(seen, ["r1"])
            expected = encode_records(loaded, max_length=8, label_to_id={"Tumor": 1})
            self.assertEqual([first, *rows], expected)

            csv_path.write_text(
                "read_id,chrom,start,end,sequence,methylation\n"
                "r1,chr1,10,14,ACGA,0100\n"
                "bad,chr1,20,24,CGAC,0\n", encoding="utf-8",
            )
            records_iter = iter_records_from_csv(csv_path, sample_id="sample-A")
            self.assertEqual(next(records_iter).read_id, "r1")
            with self.assertRaisesRegex(ValueError, "equal length"):
                next(records_iter)

    def test_manifest_does_not_retain_read_rows(self):
        active = 0
        peak = 0

        class TrackedRow(dict):
            def __init__(self, index):
                nonlocal active, peak
                super().__init__(example_row(index))
                active += 1
                peak = max(peak, active)

            def __del__(self):
                nonlocal active
                active -= 1

        rows = (TrackedRow(index) for index in range(10000))
        manifest = build_dataset_manifest(rows, split="train", source="test")
        self.assertEqual(manifest["row_count"], 10000)
        self.assertEqual(manifest["sample_count"], 1)
        self.assertEqual(manifest["label_distribution"], {"Tumor": 10000})
        self.assertLessEqual(peak, 2)
        self.assertEqual(active, 0)


class ArrowWriterTests(unittest.TestCase):
    def setUp(self):
        try:
            import pyarrow as pa
        except ModuleNotFoundError:
            self.skipTest("pyarrow is unavailable")
        self.pa = pa

    def test_streams_rows_before_consuming_next_batch(self):
        produced = 0
        flushes = []

        def rows():
            nonlocal produced
            for index in range(5):
                produced += 1
                yield example_row(index)

        real_new_file = self.pa.ipc.new_file

        class TrackingWriter:
            def __init__(self, *args, **kwargs):
                self.writer = real_new_file(*args, **kwargs)

            def __enter__(self):
                return self

            def __exit__(self, *args):
                self.writer.close()

            def write_table(self, table, **kwargs):
                flushes.append((produced, table.num_rows))
                self.writer.write_table(table, **kwargs)

        with tempfile.TemporaryDirectory() as tmpdir:
            with patch.object(self.pa.ipc, "new_file", TrackingWriter):
                result = ArrowDatasetWriter(tmpdir, batch_size=2).write(rows(), source="test")
            self.assertEqual(flushes, [(2, 2), (4, 2), (5, 1)])
            with self.pa.ipc.open_file(str(result.arrow_path)) as reader:
                self.assertEqual(reader.num_record_batches, 3)
                self.assertEqual(reader.read_all().to_pylist(), [example_row(index) for index in range(5)])
            manifest = json.loads(result.manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(manifest["row_count"], 5)
            self.assertEqual(set(Path(tmpdir).iterdir()), {result.arrow_path, result.manifest_path})

    def test_writer_failure_leaves_no_dataset_manifest_lock_or_temporary_files(self):
        closed = []

        def failing_rows():
            try:
                yield example_row(0)
                yield example_row(1)
                raise RuntimeError("source failed")
            finally:
                closed.append(True)

        with tempfile.TemporaryDirectory() as tmpdir:
            with self.assertRaisesRegex(RuntimeError, "source failed"):
                ArrowDatasetWriter(tmpdir, batch_size=2).write(failing_rows(), source="test")
            self.assertEqual(list(Path(tmpdir).iterdir()), [])
            self.assertEqual(closed, [True])

    def test_later_extra_columns_fail_instead_of_silently_dropping_data(self):
        rows = [example_row(0), {**example_row(1), "extra": 2}]
        with tempfile.TemporaryDirectory() as tmpdir:
            with self.assertRaisesRegex(ValueError, "same columns"):
                ArrowDatasetWriter(tmpdir, batch_size=1).write(iter(rows), source="test")
            self.assertEqual(list(Path(tmpdir).iterdir()), [])

    def test_later_fractional_values_cannot_silently_truncate_to_first_batch_integers(self):
        rows = [{"value": 1}, {"value": 1.5}]
        with tempfile.TemporaryDirectory() as tmpdir:
            with self.assertRaises(self.pa.ArrowInvalid):
                ArrowDatasetWriter(tmpdir, batch_size=1).write(iter(rows), source="test")
            self.assertEqual(list(Path(tmpdir).iterdir()), [])

    def test_existing_dataset_or_manifest_is_protected_before_consuming_rows(self):
        for name in ("train.arrow", "train.manifest.json"):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmpdir:
                sentinel = Path(tmpdir) / name
                sentinel.write_text("keep", encoding="utf-8")

                def unread_rows():
                    self.fail("An existing output must be rejected before reading the source")
                    yield

                with self.assertRaises(FileExistsError):
                    ArrowDatasetWriter(tmpdir).write(unread_rows(), source="test")
                self.assertEqual(sentinel.read_text(encoding="utf-8"), "keep")
                self.assertEqual(list(Path(tmpdir).iterdir()), [sentinel])

    def test_competing_manifest_is_kept_and_partial_dataset_removed(self):
        publish_file = arrow._publish_file

        def compete(staged, output):
            if output.name == "train.manifest.json":
                output.write_text("competing output", encoding="utf-8")
                raise FileExistsError(str(output))
            publish_file(staged, output)

        with tempfile.TemporaryDirectory() as tmpdir:
            with patch.object(arrow, "_publish_file", side_effect=compete):
                with self.assertRaises(FileExistsError):
                    ArrowDatasetWriter(tmpdir).write([example_row(0)], source="test")
            output = Path(tmpdir) / "train.manifest.json"
            self.assertEqual(output.read_text(encoding="utf-8"), "competing output")
            self.assertEqual(list(Path(tmpdir).iterdir()), [output])

    def test_empty_input_still_produces_readable_arrow_and_zero_manifest(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            result = ArrowDatasetWriter(tmpdir).write(iter(()), source="empty")
            with self.pa.ipc.open_file(str(result.arrow_path)) as reader:
                self.assertEqual(reader.read_all().num_rows, 0)
            self.assertEqual(result.row_count, 0)
            self.assertEqual(json.loads(result.manifest_path.read_text())["columns"], [])

    def test_split_cannot_escape_output_directory(self):
        for split in ("../test", "a/b", "a\\b", "", ".", "..", "/tmp/out"):
            with self.subTest(split=split), self.assertRaises(ValueError):
                ArrowDatasetWriter("unused", split=split)
            with self.subTest(hf_split=split), self.assertRaises(ValueError):
                HuggingFaceDatasetWriter("unused", split=split)


class HuggingFaceWriterSafetyTests(unittest.TestCase):
    """Stub only save_to_disk I/O; full datasets integration requires its optional runtime."""

    def test_staged_save_success_and_failure_cleanup(self):
        fake_module = types.ModuleType("datasets")

        class FakeDataset:
            fail = False

            @classmethod
            def from_list(cls, rows):
                return cls()

            def save_to_disk(self, path):
                target = Path(path)
                target.mkdir()
                (target / "data.arrow").write_text("fake data", encoding="utf-8")
                if self.fail:
                    raise RuntimeError("save failed")

        fake_module.Dataset = FakeDataset
        with patch.dict(sys.modules, {"datasets": fake_module}), tempfile.TemporaryDirectory() as tmpdir:
            result = HuggingFaceDatasetWriter(tmpdir).write(iter([example_row(0)]), source="test")
            self.assertTrue((result.arrow_path / "data.arrow").is_file())
            self.assertEqual(result.row_count, 1)
            with self.assertRaises(FileExistsError):
                HuggingFaceDatasetWriter(tmpdir).write(iter([example_row(1)]), source="test")

        FakeDataset.fail = True
        with patch.dict(sys.modules, {"datasets": fake_module}), tempfile.TemporaryDirectory() as tmpdir:
            with self.assertRaisesRegex(RuntimeError, "save failed"):
                HuggingFaceDatasetWriter(tmpdir).write(iter([example_row(0)]), source="test")
            self.assertEqual(list(Path(tmpdir).iterdir()), [])


if __name__ == "__main__":
    unittest.main()
