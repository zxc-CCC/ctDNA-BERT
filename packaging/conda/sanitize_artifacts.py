"""Remove build-host metadata from local Conda artifacts without changing library code."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import tempfile
from pathlib import Path

ABOUT_FIELDS = {
    'home', 'license', 'license_family', 'summary', 'description', 'doc_url', 'dev_url',
    'identifiers', 'keywords', 'tags', 'conda_build_version', 'conda_version',
}
HOST_PATH = re.compile(rb'(?:/Users/[^/\s\"\']+|/home/[^/\s\"\']+|/Volumes/[^/\s\"\']+|[A-Z]:\\Users\\[^\\\s\"\']+)')


def write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + '\n', encoding='utf-8')


def sanitize_tree(prefix: Path) -> dict[str, object]:
    """Update installed-file inventories and hashes after removing direct_url records."""
    about_path = prefix / 'info/about.json'
    about = json.loads(about_path.read_text())
    clean = {key: value for key, value in about.items() if key in ABOUT_FIELDS}
    if not clean.get('license'):
        raise ValueError('The recipe must declare the actual license status before packaging')
    write_json(about_path, clean)
    (prefix / 'info/git').unlink(missing_ok=True)
    removed = set()
    for path in prefix.glob('site-packages/*.dist-info/direct_url.json'):
        removed.add(path.relative_to(prefix).as_posix())
        record = path.parent / 'RECORD'
        if record.is_file():
            with record.open(newline='') as handle:
                rows = [row for row in csv.reader(handle) if not row[0].endswith('/direct_url.json')]
            with record.open('w', newline='') as handle:
                csv.writer(handle, lineterminator='\n').writerows(rows)
        path.unlink()
    inventory = prefix / 'info/files'
    files = [line for line in inventory.read_text().splitlines() if line not in removed]
    inventory.write_text(''.join(line + '\n' for line in files))
    paths_file = prefix / 'info/paths.json'
    paths = json.loads(paths_file.read_text())
    paths['paths'] = [item for item in paths['paths'] if item['_path'] not in removed]
    for item in paths['paths']:
        path = prefix / item['_path']
        if path.is_file() and not path.is_symlink():
            data = path.read_bytes()
            item.update(sha256=hashlib.sha256(data).hexdigest(), size_in_bytes=len(data))
    write_json(paths_file, paths)
    for path in prefix.rglob('*'):
        if path.is_file() and not path.is_symlink() and HOST_PATH.search(path.read_bytes()):
            raise ValueError(f'Unremoved build-host path in {path.relative_to(prefix)}')
    return {'direct_url_files_removed': len(removed), 'build_environment_inventory_included': False,
            'license': clean['license'], 'installed_file_hashes_updated': True}


def sanitize_archive(package: Path, output: Path) -> dict[str, object]:
    from conda_package_handling.api import create, extract

    target = output / package.name
    if target.exists():
        raise FileExistsError(f'Refusing to overwrite {target}')
    with tempfile.TemporaryDirectory(prefix='ctdna-conda-metadata-') as temporary:
        prefix = Path(temporary)
        extract(str(package.resolve()), dest_dir=str(prefix))
        result = sanitize_tree(prefix)
        files = [path.relative_to(prefix).as_posix() for path in prefix.rglob('*') if path.is_file() or path.is_symlink()]
        create(str(prefix), files, package.name, out_folder=str(output))
    return {'package': package.name, 'sha256': hashlib.sha256(target.read_bytes()).hexdigest(), **result}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('packages', type=Path, nargs='+')
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args(argv)
    args.output_dir = args.output_dir.expanduser().resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results = [sanitize_archive(package, args.output_dir) for package in args.packages]
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
