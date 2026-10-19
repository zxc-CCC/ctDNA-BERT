import csv
import hashlib
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / 'packaging/conda/sanitize_artifacts.py'
SPEC = importlib.util.spec_from_file_location('ctdna_conda_metadata', SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class CondaMetadataTests(unittest.TestCase):
    def make_tree(self, root):
        (root / 'info').mkdir()
        metadata = root / 'site-packages/ctdna_bert-0.0.dist-info'
        metadata.mkdir(parents=True)
        record = metadata / 'RECORD'
        direct = metadata / 'direct_url.json'
        direct.write_text(json.dumps({'url': 'file:///Users/buildperson/private/source'}))
        with record.open('w', newline='') as handle:
            csv.writer(handle).writerows([['ctdna_bert-0.0.dist-info/direct_url.json', 'sha256=old', '20'],
                                         ['ctdna_bert-0.0.dist-info/RECORD', '', '']])
        (root / 'info/about.json').write_text(json.dumps({
            'license': 'MIT', 'summary': 'A package',
            'root_pkgs': [f'unrelated-{index}' for index in range(548)],
            'extra': {'parent_recipe': {'path': '/Users/buildperson/private/recipe'}},
            'env_vars': {'PATH': '/Users/buildperson/bin'},
        }))
        names = [path.relative_to(root).as_posix() for path in (record, direct)]
        (root / 'info/files').write_text('\n'.join(names) + '\n')
        (root / 'info/paths.json').write_text(json.dumps({'paths_version': 1, 'paths': [
            {'_path': name, 'sha256': 'old', 'size_in_bytes': 0, 'path_type': 'hardlink'} for name in names
        ]}))
        return metadata

    def test_host_metadata_is_removed_and_installed_file_inventories_remain_consistent(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            metadata = self.make_tree(root)
            report = MODULE.sanitize_tree(root)
            self.assertEqual(report['direct_url_files_removed'], 1)
            self.assertFalse((metadata / 'direct_url.json').exists())
            about = json.loads((root / 'info/about.json').read_text())
            self.assertEqual(about, {'license': 'MIT', 'summary': 'A package'})
            self.assertNotIn('direct_url', (root / 'info/files').read_text())
            self.assertNotIn('direct_url', (metadata / 'RECORD').read_text())
            paths = json.loads((root / 'info/paths.json').read_text())['paths']
            self.assertEqual(len(paths), 1)
            self.assertEqual(paths[0]['sha256'], hashlib.sha256((metadata / 'RECORD').read_bytes()).hexdigest())
            self.assertEqual(paths[0]['size_in_bytes'], (metadata / 'RECORD').stat().st_size)

    def test_unexpected_host_path_stops_artifact_creation(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.make_tree(root)
            (root / 'unexpected.json').write_text(json.dumps({'build_path': '/Volumes/private_disk/code'}))
            with self.assertRaisesRegex(ValueError, 'Unremoved build-host path in unexpected.json'):
                MODULE.sanitize_tree(root)


if __name__ == '__main__':
    unittest.main()
