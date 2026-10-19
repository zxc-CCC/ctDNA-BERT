import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class SourceCheckoutEntrypointTests(unittest.TestCase):
    def test_all_numbered_scripts_print_plans_from_another_directory_without_pythonpath(self):
        environment = dict(os.environ)
        environment.pop("PYTHONPATH", None)
        for entrypoint in sorted((ROOT / "pipelines").glob("[0-9][0-9]_*.py")):
            with self.subTest(entrypoint=entrypoint.name):
                result = subprocess.run([sys.executable, str(entrypoint), "--dry-run"],
                                        cwd=tempfile.gettempdir(), env=environment, capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr)
                manifest = json.loads(result.stdout)
                self.assertIsInstance(manifest, dict)
                if "inputs_checked" in manifest:
                    self.assertFalse(manifest["inputs_checked"])


if __name__ == "__main__":
    unittest.main()
