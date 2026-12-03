"""Protect model installation from corruption, unsafe paths and accidental replacement."""
import hashlib
import json
from pathlib import Path
import zipfile

import pytest

from tools.setup_models import digest, install


def bundle(tmp_path, *, name='runs/demo/model.bin', bad_payload_hash=False, symlink=False):
    root = tmp_path / 'project'
    (root / 'app').mkdir(parents=True)
    (root / 'app/server.py').write_text('# compatible source\n')
    payload = b'test model fixture'
    manifest = {'format': 'fakeout_inference_bundle_v1', 'model_id': 'fixture',
                'files': {name: {'sha256': '0' * 64 if bad_payload_hash else hashlib.sha256(payload).hexdigest(),
                                 'size': len(payload)}},
                'source_sha256': {'app/server.py': digest(root / 'app/server.py')}}
    encoded = json.dumps(manifest).encode()
    archive = tmp_path / 'models.zip'
    with zipfile.ZipFile(archive, 'w') as out:
        out.writestr('BUNDLE_MANIFEST.json', encoded)
        entry = zipfile.ZipInfo(name)
        if symlink:
            entry.create_system = 3
            entry.external_attr = 0o120777 << 16
        out.writestr(entry, payload)
    descriptor = {'model_id': 'fixture', 'size': archive.stat().st_size,
                  'sha256': digest(archive), 'manifest_sha256': hashlib.sha256(encoded).hexdigest(),
                  'uncompressed_size': len(payload), 'file_count': 1}
    return root, archive, descriptor, payload


def test_verified_install_is_repeatable(tmp_path):
    root, archive, descriptor, payload = bundle(tmp_path)
    install(archive, descriptor, root)
    install(archive, descriptor, root)
    assert (root / 'runs/demo/model.bin').read_bytes() == payload


def test_corrupt_download_is_rejected_before_installation(tmp_path):
    root, archive, descriptor, _ = bundle(tmp_path)
    archive.write_bytes(archive.read_bytes() + b'corrupt')
    with pytest.raises(ValueError, match='checksum/size'):
        install(archive, descriptor, root)
    assert not (root / 'runs').exists()


def test_changed_source_cannot_use_incompatible_models(tmp_path):
    root, archive, descriptor, _ = bundle(tmp_path)
    (root / 'app/server.py').write_text('# changed runtime\n')
    with pytest.raises(ValueError, match='Source and trained bundle differ'):
        install(archive, descriptor, root)
    assert not (root / 'runs').exists()


def test_invalid_payload_hash_does_not_install_any_model(tmp_path):
    root, archive, descriptor, _ = bundle(tmp_path, bad_payload_hash=True)
    with pytest.raises(ValueError, match='Artifact checksum mismatch'):
        install(archive, descriptor, root)
    assert not (root / 'runs').exists()


@pytest.mark.parametrize('name', ['runs/../../outside.bin', '/tmp/outside.bin', 'data/private.bin'])
def test_archive_cannot_write_outside_model_directories(tmp_path, name):
    root, archive, descriptor, _ = bundle(tmp_path, name=name)
    with pytest.raises(ValueError, match='Unsafe bundle path'):
        install(archive, descriptor, root)
    assert not (root / 'runs').exists()


def test_existing_model_is_preserved_without_explicit_replace(tmp_path):
    root, archive, descriptor, payload = bundle(tmp_path)
    target = root / 'runs/demo/model.bin'
    target.parent.mkdir(parents=True)
    target.write_bytes(b'existing model')
    with pytest.raises(FileExistsError, match='Existing model differs'):
        install(archive, descriptor, root)
    assert target.read_bytes() == b'existing model'
    install(archive, descriptor, root, replace=True)
    assert target.read_bytes() == payload


def test_archive_symlinks_are_rejected(tmp_path):
    root, archive, descriptor, _ = bundle(tmp_path, symlink=True)
    with pytest.raises(ValueError, match='symbolic link'):
        install(archive, descriptor, root)


def test_destination_symlink_cannot_escape_project(tmp_path):
    root, archive, descriptor, _ = bundle(tmp_path)
    elsewhere = tmp_path / 'elsewhere'
    elsewhere.mkdir()
    (root / 'runs').symlink_to(elsewhere, target_is_directory=True)
    with pytest.raises(ValueError, match='escapes project root'):
        install(archive, descriptor, root)
    assert not list(elsewhere.iterdir())
