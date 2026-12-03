"""Keep the runtime split small without losing research entry points or frozen sources."""
import hashlib
import importlib.util
import json
from pathlib import Path
import zipfile

import pytest

from tools.export_models import refresh_bindings
from tools.research_workspace import create_workspace

ROOT = Path(__file__).resolve().parents[1]


def test_research_modules_are_moved_without_duplicate_runtime_files():
    layout = json.loads((ROOT / 'research/layout.json').read_text())
    for name in layout['research_modules']:
        path = ROOT / 'research' / (name + '.py')
        assert not (ROOT / 'src' / path.name).exists()
        assert hashlib.sha256(path.read_bytes()).hexdigest() == layout['research_source_sha256']['research/' + path.name]
        assert Path(importlib.util.find_spec('src.' + name).origin) == path
    for name in layout['runtime_imports'] + layout['frozen_integrity_dependencies']:
        assert (ROOT / 'src' / (name + '.py')).is_file()


def test_legacy_workspace_restores_bytes_and_shares_only_explicit_directories(tmp_path):
    root = tmp_path / 'project'
    for folder in ('src', 'research', 'runs', 'data', 'models'):
        (root / folder).mkdir(parents=True)
    (root / 'src/predict.py').write_text('# runtime\n')
    (root / 'research/train.py').write_text('# original research bytes\n')
    output = create_workspace(tmp_path / 'workspace', root)
    assert (output / 'src/train.py').read_bytes() == (root / 'research/train.py').read_bytes()
    assert (output / 'src/predict.py').is_file()
    assert (output / 'runs').is_symlink() and (output / 'runs').resolve() == root / 'runs'
    with pytest.raises(ValueError, match='outside the project'):
        create_workspace(root / 'nested', root)
    with pytest.raises(FileExistsError):
        create_workspace(output, root)


def test_bundle_refresh_preserves_models_and_binds_only_actual_runtime(tmp_path, monkeypatch):
    import tools.export_models as exporter
    root = tmp_path / 'project'
    (root / 'src').mkdir(parents=True)
    (root / 'research').mkdir()
    (root / 'app').mkdir()
    (root / 'src/predict.py').write_bytes(b'# runtime')
    (root / 'research/train.py').write_bytes(b'# historical research')
    h = lambda b: hashlib.sha256(b).hexdigest()
    payload = b'model parameters'
    old = tmp_path / 'old.zip'
    manifest = {'format': 'fakeout_inference_bundle_v1', 'model_id': 'fixture', 'export': 'original',
                'files': {'runs/model.bin': {'size': len(payload), 'sha256': h(payload)}},
                'source_sha256': {'src/predict.py': h(b'# runtime'), 'src/train.py': h(b'# historical research')}}
    with zipfile.ZipFile(old, 'w') as archive:
        archive.writestr('BUNDLE_MANIFEST.json', json.dumps(manifest))
        archive.writestr('runs/model.bin', payload)
    monkeypatch.setattr(exporter, 'ROOT', root)
    out = tmp_path / 'new.zip'
    refresh_bindings(old, out)
    with zipfile.ZipFile(out) as archive:
        refreshed = json.loads(archive.read('BUNDLE_MANIFEST.json'))
        assert archive.read('runs/model.bin') == payload
        assert set(refreshed['source_sha256']) == {'src/predict.py'}
    (root / 'src/predict.py').write_bytes(b'# changed scorer')
    with pytest.raises(ValueError, match='Source content changed'):
        refresh_bindings(old, tmp_path / 'wrong.zip')
