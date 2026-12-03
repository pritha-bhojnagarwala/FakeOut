"""Download and verify the pinned FakeOut research inference bundle (stdlib only)."""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import stat
import tempfile
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def checked_path(name):
    path = PurePosixPath(name)
    if (not name or '\\' in name or path.is_absolute() or '..' in path.parts
            or path.as_posix() != name or path.parts[0] not in ('runs', 'models')):
        raise ValueError('Unsafe bundle path')
    return path


def validate_archive(archive_path, descriptor, root):
    if (archive_path.stat().st_size != descriptor['size']
            or digest(archive_path) != descriptor['sha256']):
        raise ValueError('Archive checksum/size does not match the pinned release')
    with zipfile.ZipFile(archive_path) as archive:
        infos = archive.infolist()
        names = [entry.filename for entry in infos]
        if len(names) != len(set(names)) or 'BUNDLE_MANIFEST.json' not in names:
            raise ValueError('Duplicate entries or missing bundle manifest')
        info = archive.getinfo('BUNDLE_MANIFEST.json')
        if info.file_size > 2 * 1024**2:
            raise ValueError('Oversized bundle manifest')
        encoded = archive.read(info)
        if hashlib.sha256(encoded).hexdigest() != descriptor['manifest_sha256']:
            raise ValueError('Bundle manifest checksum mismatch')
        manifest = json.loads(encoded)
        if manifest['format'] != 'fakeout_inference_bundle_v1' or manifest['model_id'] != descriptor['model_id']:
            raise ValueError('Unsupported inference bundle')
        if set(names) != set(manifest['files']) | {'BUNDLE_MANIFEST.json'}:
            raise ValueError('Archive contents do not match the manifest')
        if len(manifest['files']) != descriptor['file_count']:
            raise ValueError('Wrong artifact count')
        total = 0
        for name, expected in manifest['files'].items():
            checked_path(name)
            info = archive.getinfo(name)
            if info.file_size != expected['size'] or stat.S_ISLNK(info.external_attr >> 16):
                raise ValueError('Wrong file size or symbolic link in bundle')
            total += info.file_size
            target = root / name
            if not target.resolve().is_relative_to(root.resolve()):
                raise ValueError('Installation path escapes project root')
        if total != descriptor['uncompressed_size']:
            raise ValueError('Wrong uncompressed size')
        for name, expected in manifest['source_sha256'].items():
            path = PurePosixPath(name)
            if (path.is_absolute() or '..' in path.parts or path.parts[0] not in ('src', 'app')
                    or not (root / name).is_file() or digest(root / name) != expected):
                raise ValueError('Source and trained bundle differ: ' + name)
        return manifest


def install(archive_path, descriptor, root=ROOT, replace=False):
    root = Path(root).resolve()
    manifest = validate_archive(Path(archive_path), descriptor, root)
    # Preflight all existing files before changing anything.
    for name, expected in manifest['files'].items():
        target = root / name
        if target.exists() and digest(target) != expected['sha256'] and not replace:
            raise FileExistsError('Existing model differs: ' + name + '. Use a clean clone; --replace explicitly allows replacement.')
    with tempfile.TemporaryDirectory(prefix='fakeout-verified-models-') as temporary:
        stage = Path(temporary)
        with zipfile.ZipFile(archive_path) as archive:
            for name, expected in manifest['files'].items():
                target = stage / name
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(name) as source, target.open('wb') as output:
                    shutil.copyfileobj(source, output, 1024 * 1024)
                if digest(target) != expected['sha256']:
                    raise ValueError('Artifact checksum mismatch: ' + name)
        # All files have been verified; each replacement is atomic on the destination filesystem.
        for name, expected in manifest['files'].items():
            target = root / name
            if target.exists() and digest(target) == expected['sha256']:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=target.parent, prefix='.install-', delete=False) as output:
                candidate = Path(output.name)
                with (stage / name).open('rb') as source:
                    shutil.copyfileobj(source, output, 1024 * 1024)
            try:
                os.replace(candidate, target)
            finally:
                candidate.unlink(missing_ok=True)
    print('Installed and verified', len(manifest['files']), 'artifacts for', manifest['model_id'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, help='Use an already downloaded pinned archive')
    parser.add_argument('--replace', action='store_true', help='Explicitly replace conflicting local artifacts')
    args = parser.parse_args()
    descriptor = json.loads((ROOT / 'models/release.json').read_text())
    if args.archive:
        install(args.archive, descriptor, replace=args.replace)
        return
    url = descriptor['url']
    if not url.startswith('https://github.com/pritha-bhojnagarwala/FakeOut/releases/download/'):
        raise ValueError('Unexpected release download host/path')
    print('Downloading verified research model bundle (about', round(descriptor['size'] / 1024**2), 'MiB)...', flush=True)
    with tempfile.TemporaryDirectory(prefix='fakeout-download-') as temporary:
        archive = Path(temporary) / 'models.zip'
        request = urllib.request.Request(url, headers={'User-Agent': 'FakeOut-course-setup/1'})
        with urllib.request.urlopen(request, timeout=90) as response, archive.open('wb') as output:
            size = 0
            while block := response.read(1024 * 1024):
                size += len(block)
                if size > descriptor['size']:
                    raise ValueError('Download exceeds pinned size')
                output.write(block)
        install(archive, descriptor, replace=args.replace)


if __name__ == '__main__':
    main()
