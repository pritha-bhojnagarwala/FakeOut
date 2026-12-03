"""Export only inference artifacts; keep the working training runs untouched."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = '''
runs/spatial_full_local_fresh_v1/selected.pt
runs/temporal_gru_v1/best.pt
runs/temporal_gru_v1/test_selection_lock.json
runs/temporal_gru_v1/test_selection_lock.sha256
runs/frequency_fft_v1/report.json
runs/motion_upgrade_hybrid_v1/model.json
runs/motion_upgrade_hybrid_v1/aggregate.joblib
runs/motion_upgrade_dense_heads_v1/model.json
runs/motion_upgrade_dense_heads_v1/classifiers.joblib
runs/motion_mouth_speech_head_v1/model.json
runs/motion_mouth_speech_head_v1/classifier.joblib
runs/lip_audio_heads_v1/model.json
runs/lip_audio_heads_v1/classifier.joblib
runs/fusion_v1/model.json
runs/improve_v4/model.json
runs/improve_v4/branches/small_mlp/best.pt
runs/improve_v4/branches/gru/best.pt
runs/improve_v4/branches/spectrum_cnn/best.pt
runs/improve_v4/fusion/model.joblib
runs/robust_v2/spatial/matched_pairs/selected.pt
runs/improve_v4/retention/model.json
runs/improve_v4/retention/weights.json
runs/improve_v4/anchored/release/model.json
runs/improve_v4/anchored/release/weights.json
runs/experiments_v5/model.json
runs/experiments_v5/fusion/weights.json
runs/experiments_v5/uncertainty/policy.json
runs/experiments_v5/encoders/selection.json
runs/experiments_v5/branch_selection.json
runs/experiments_v5/temporal/dense/best.pt
runs/experiments_v5/temporal/sparse/best.pt
runs/experiments_v5/encoders/corruption/best.pt
models/lipreading/resnet18_mstcn_video.pth
'''.split()


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def transform(value, string_function):
    if isinstance(value, dict):
        return {string_function(k) if isinstance(k, str) else k: transform(v, string_function)
                for k, v in value.items()}
    if isinstance(value, list):
        return [transform(v, string_function) for v in value]
    if isinstance(value, tuple):
        return tuple(transform(v, string_function) for v in value)
    return string_function(value) if isinstance(value, str) else value


def portable_string(value):
    prefix = str(ROOT) + '/'
    if prefix in value:
        return value.replace(prefix, '')
    if '/Users/' in value or '/home/' in value or '/root/' in value:
        raise ValueError('Unexpected external machine path in inference metadata')
    return value



def runtime_sources():
    """Bind actual application files, without requiring archived experiments."""
    return {str(p.relative_to(ROOT)): digest(p)
            for folder in ('src', 'app')
            for p in sorted((ROOT / folder).rglob('*'))
            if p.is_file() and p.suffix in ('.py', '.js', '.html')}


def refresh_bindings(source, destination):
    """Repackage an unpublished release after a byte-preserving source move."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError('Choose a new export filename')
    with zipfile.ZipFile(source) as old:
        manifest = json.loads(old.read('BUNDLE_MANIFEST.json'))
        for relative, expected in manifest['source_sha256'].items():
            path = ROOT / relative
            if not path.exists() and relative.startswith('src/'):
                path = ROOT / 'research' / Path(relative).name
            if not path.is_file() or digest(path) != expected:
                raise ValueError('Source content changed; cannot just relocate bindings: ' + relative)
        manifest['source_sha256'] = runtime_sources()
        manifest['export'] += ' Source layout reorganised; research-only modules are not required by inference.'
        with zipfile.ZipFile(destination, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=4) as new:
            encoded = (json.dumps(manifest, indent=2) + '\n').encode()
            new.writestr('BUNDLE_MANIFEST.json', encoded)
            for name, expected in manifest['files'].items():
                payload = old.read(name)
                if len(payload) != expected['size'] or hashlib.sha256(payload).hexdigest() != expected['sha256']:
                    raise ValueError('Changed model payload: ' + name)
                new.writestr(old.getinfo(name), payload)
    return {'format': manifest['format'], 'model_id': manifest['model_id'],
            'sha256': digest(destination), 'size': destination.stat().st_size,
            'uncompressed_size': sum(f['size'] for f in manifest['files'].values()),
            'file_count': len(manifest['files']),
            'manifest_sha256': hashlib.sha256(encoded).hexdigest()}


def export(destination):
    import torch
    destination = Path(destination).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError('Choose a new export filename')
    originals = {p: digest(ROOT / p) for p in ARTIFACTS}
    with tempfile.TemporaryDirectory(prefix='fakeout-model-export-') as directory:
        stage = Path(directory)
        for relative in ARTIFACTS:
            source, target = ROOT / relative, stage / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            if source.suffix == '.json':
                data = json.loads(source.read_text())
                if relative == 'runs/frequency_fft_v1/report.json':
                    # Inference needs coefficients/threshold only, not per-video evaluation records.
                    variant = data['results']['dct_fft']
                    data = {'interval_seconds': data['interval_seconds'], 'results': {'dct_fft': {
                        'model': variant['model'], 'metrics': {'overall': {
                            'threshold': variant['metrics']['overall']['threshold']}}}}}
                clean = transform(data, portable_string)
                if clean == json.loads(source.read_text()):
                    shutil.copyfile(source, target)
                else:
                    target.write_text(json.dumps(clean, indent=2, allow_nan=False) + '\n')
            elif source.suffix == '.pt':
                saved = torch.load(source, map_location='cpu', weights_only=True)
                # Only checkpoint metadata is transformed; every learned tensor is retained.
                changed = []
                def convert(value):
                    replacement = portable_string(value)
                    if replacement != value:
                        changed.append(True)
                    return replacement
                clean = transform(saved, convert)
                if changed:
                    torch.save(clean, target)
                else:
                    shutil.copyfile(source, target)
            else:
                shutil.copyfile(source, target)
        # Rebind modified checkpoint/config digests through the nested frozen chain.
        # This does not fit anything or change thresholds, coefficients or tensor values.
        templates = {p: json.loads((stage / p).read_text())
                     for p in ARTIFACTS if p.endswith('.json')}
        for _ in range(30):
            mapping = {originals[p]: digest(stage / p) for p in ARTIFACTS}
            changed = False
            for relative in ARTIFACTS:
                target = stage / relative
                if target.suffix == '.json':
                    before = json.loads(target.read_text())
                    after = transform(templates[relative], lambda x: mapping.get(x, x))
                    if before != after:
                        target.write_text(json.dumps(after, indent=2, allow_nan=False) + '\n')
                        changed = True
                elif relative.endswith('test_selection_lock.sha256'):
                    target.write_text(digest(stage / 'runs/temporal_gru_v1/test_selection_lock.json') + '\n')
                elif relative == 'runs/temporal_gru_v1/best.pt':
                    before = torch.load(target, map_location='cpu', weights_only=True)
                    current = digest(stage / 'runs/spatial_full_local_fresh_v1/selected.pt')
                    if before['spatial_checkpoint_sha256'] != current:
                        before['spatial_checkpoint_sha256'] = current
                        torch.save(before, target)
                        changed = True
            if not changed:
                break
        else:
            raise RuntimeError('Integrity bindings did not converge')
        notices = stage / 'models/RELEASE_NOTICES.txt'
        notices.write_text('FakeOut course research prototype. No datasets or uploads included.\n'
                           'Locally trained models use FF++, Celeb-DF and LAV-DF as documented.\n'
                           'The upstream LRW encoder is for research/private study and comparative\n'
                           'prototypes under the following retained license. No commercial use.\n\n'
                           + (ROOT / 'third_party/lipreading/LICENSE').read_text())
        files = ARTIFACTS + ['models/RELEASE_NOTICES.txt']
        manifest = {'format': 'fakeout_inference_bundle_v1', 'model_id': 'experiments_v5',
                    'files': {p: {'sha256': digest(stage / p), 'size': (stage / p).stat().st_size}
                              for p in files},
                    'source_sha256': runtime_sources(),
                    'export': 'Inference-only; metadata paths relocated and dependent hashes updated. Learned tensors, fitted estimators and decision settings unchanged.'}
        with zipfile.ZipFile(destination, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=4) as archive:
            archive.writestr('BUNDLE_MANIFEST.json', json.dumps(manifest, indent=2) + '\n')
            for relative in files:
                archive.write(stage / relative, relative)
        return {'format': manifest['format'], 'model_id': manifest['model_id'],
                'sha256': digest(destination), 'size': destination.stat().st_size,
                'uncompressed_size': sum(item['size'] for item in manifest['files'].values()),
                'file_count': len(files),
                'manifest_sha256': hashlib.sha256((json.dumps(manifest, indent=2) + '\n').encode()).hexdigest()}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--refresh-archive', type=Path, help='Rebind an unpublished bundle after source relocation; model bytes must be unchanged')
    args = parser.parse_args()
    result = refresh_bindings(args.refresh_archive, args.output) if args.refresh_archive else export(args.output)
    print(json.dumps(result, indent=2))
