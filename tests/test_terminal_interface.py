import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from ctdna_bert import __version__

ROOT = Path(__file__).resolve().parents[1]


class TerminalInterfaceTests(unittest.TestCase):
    def run_cli(self, *arguments, output_encoding="utf-8"):
        environment = {**os.environ, "PYTHONIOENCODING": output_encoding}
        environment.pop("PYTHONPATH", None)
        return subprocess.run([sys.executable, "-B", str(ROOT / "ctdna-bert"), *arguments],
                              cwd=tempfile.gettempdir(), env=environment, capture_output=True, encoding="utf-8")

    def test_logo_is_available_in_help_and_as_a_standalone_display(self):
        standalone = self.run_cli("--logo")
        self.assertEqual(standalone.returncode, 0, standalone.stderr)
        rows = standalone.stdout.splitlines()[:5]
        self.assertTrue(all("█" in row for row in rows))
        self.assertIn(f"ctDNA-BERT {__version__}", standalone.stdout)
        self.assertNotIn("usage:", standalone.stdout)
        for arguments in ((), ("--help",)):
            with self.subTest(arguments=arguments):
                result = self.run_cli(*arguments)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(result.stdout.splitlines()[:5], rows)
                self.assertIn("existing MHAPX files", result.stdout)
                self.assertIn("patient-grouped classification", result.stdout)
                self.assertIn("Model weights: restricted access", result.stdout)
        plain = self.run_cli("--no-logo", "--help")
        self.assertEqual(plain.returncode, 0, plain.stderr)
        self.assertNotIn("█", plain.stdout)
        self.assertIn("Workflows:", plain.stdout)

    def test_ascii_override_and_encoding_fallback_are_usable(self):
        explicit = self.run_cli("--ascii", "--logo")
        fallback = self.run_cli("--logo", output_encoding="ascii")
        for result in (explicit, fallback):
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("####", result.stdout)
            self.assertNotIn("█", result.stdout)
            result.stdout.encode("ascii")
        self.assertEqual(explicit.stdout, fallback.stdout)
        help_page = self.run_cli("--help", output_encoding="ascii")
        self.assertEqual(help_page.returncode, 0, help_page.stderr)
        help_page.stdout.encode("ascii")

    def test_display_options_preserve_machine_output_and_do_not_start_workflows(self):
        version = self.run_cli("--version")
        self.assertEqual(version.stdout, f"ctdna-bert {__version__}\n")
        for display in ("--ascii", "--no-logo"):
            result = self.run_cli(display, "pretrain", "--dry-run", "--seed", "123")
            self.assertEqual(result.returncode, 0, result.stderr)
            report = json.loads(result.stdout)
            self.assertEqual(report["parameters"]["seed"], 123)
            self.assertFalse(report["inputs_checked"])
        for arguments in (("--logo", "pretrain", "--dry-run"), ("--logo", "--no-logo")):
            result = self.run_cli(*arguments)
            self.assertEqual(result.returncode, 2)
            self.assertEqual(result.stdout, "")

    def test_help_and_logo_work_without_site_packages(self):
        for option in ("--logo", "--help"):
            code = (f"import sys; sys.path.insert(0, {str(ROOT / 'src')!r}); "
                    f"from ctdna_bert.cli import main; main([{option!r}])")
            result = subprocess.run([sys.executable, "-S", "-B", "-c", code],
                                    cwd=tempfile.gettempdir(), capture_output=True, encoding="utf-8",
                                    env={**os.environ, "PYTHONIOENCODING": "utf-8"})
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("ctDNA-BERT", result.stdout)


if __name__ == "__main__":
    unittest.main()
