#!/usr/bin/env python3
"""Copy the Git-selected source into an isolated repository; never push."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def git(*args, cwd=ROOT):
    return subprocess.check_output(['git', *args], cwd=cwd, stderr=subprocess.PIPE)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs/publish-ready')
    args = parser.parse_args()
    destination = args.output.resolve()
    if destination == ROOT or ROOT.is_relative_to(destination):
        parser.error('output must not contain the source repository')
    if destination.exists():
        parser.error(f'output already exists: {destination}')
    manifest_path = destination.with_name(destination.name + '.manifest.json')
    if manifest_path.exists():
        parser.error(f'manifest already exists: {manifest_path}')

    # Separate metadata also works when the workspace .git is unavailable.
    with tempfile.TemporaryDirectory(prefix='glioma-selection-') as temp:
        git('init', '--quiet', temp)
        metadata = str(Path(temp) / '.git')
        selected = git('--git-dir=' + metadata, '--work-tree=' + str(ROOT),
                       'ls-files', '--others', '--exclude-standard', '-z')
    files = [Path(p.decode('utf-8')) for p in selected.split(b'\0') if p]
    if not files:
        parser.error('no publishable files selected')
    for relative in files:
        source = ROOT / relative
        if source.is_symlink() or any(p.is_symlink() for p in source.parents):
            parser.error(f'symlink cannot be published: {relative}')
        if source.stat().st_size > 10 * 1024 * 1024:
            parser.error(f'unexpected file over 10 MiB: {relative}')

    destination.mkdir(parents=True)
    manifest = []
    for relative in sorted(files):
        source, target = ROOT / relative, destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        manifest.append({'path': relative.as_posix(), 'bytes': target.stat().st_size,
                         'sha256': hashlib.sha256(target.read_bytes()).hexdigest()})
    git('init', '--quiet', '--initial-branch=main', cwd=destination)
    git('add', '--all', cwd=destination)
    manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps({'destination': str(destination), 'files': len(files),
                      'bytes': sum(f['bytes'] for f in manifest),
                      'manifest': str(manifest_path), 'staged': True}, indent=2))


if __name__ == '__main__':
    main()
