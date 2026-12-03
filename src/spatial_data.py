"""Prepare FF++ crops and leakage-resistant source groups for spatial training."""
import argparse
import hashlib
import json
import random
import re
from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from .video_utils import create_yunet_detector, process_video, DEFAULT_YUNET_MODEL


def image_transform():
    # The saved PNG is read as RGB; ImageNet normalization happens exactly once.
    return transforms.Compose([
        transforms.Resize((224, 224), antialias=True),
        transforms.ToTensor(),
        transforms.Normalize([.485, .456, .406], [.229, .224, .225]),
    ])


def discover_videos(root, compression='c23'):
    root = Path(root).resolve()
    videos = []
    for path in sorted(root.rglob('*.mp4')):
        parts = path.relative_to(root).parts
        if path.name.startswith('._') or '__MACOSX' in parts:
            continue
        if len(parts) != 5 or parts[2:4] != (compression, 'videos'):
            continue
        category, method = parts[:2]
        if category == 'original_sequences' and method == 'youtube':
            if not re.fullmatch(r'\d+', path.stem):
                raise ValueError(f'Unknown original ID format: {path}')
            label, sources = 0, [path.stem]
        elif category == 'manipulated_sequences':
            if not re.fullmatch(r'\d+_\d+', path.stem):
                raise ValueError(f'Unknown manipulated ID format: {path}')
            label, sources = 1, sorted(set(path.stem.split('_')))
        else:
            continue
        videos.append({'video_id': f'{method}:{path.stem}', 'video_path': str(path),
                       'label': label, 'manipulation_type': method if label else 'original',
                       'compression': compression, 'source_ids': sources,
                       'video_sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
    if not videos:
        raise ValueError('No supported FF++ videos found')
    # Conservative connected components: both IDs in a manipulation stay together.
    parent = {}
    def find(x):
        parent.setdefault(x, x)
        if parent[x] != x:
            parent[x] = find(parent[x])
        return parent[x]
    for video in videos:
        sources = video['source_ids']
        for source in sources:
            parent[find(source)] = find(sources[0])
    components = {}
    for source in list(parent):
        components.setdefault(find(source), []).append(source)
    for video in videos:
        video['group_id'] = 'source_' + '_'.join(sorted(components[find(video['source_ids'][0])]))
    if len({v['video_id'] for v in videos}) != len(videos):
        raise ValueError('Duplicate video IDs')
    return videos


def assign_splits(videos, pilot=False, seed=42):
    groups = sorted({v['group_id'] for v in videos})
    if pilot:
        mapping = {g: 'train' for g in groups}
    else:
        if len(groups) < 5:
            raise ValueError('Need at least five independent source groups for train/validation/test. Use --pilot only for a training sanity check.')
        random.Random(seed).shuffle(groups)
        n = max(1, round(len(groups) * .2))
        mapping = {g: ('test' if i < n else 'val' if i < 2*n else 'train') for i, g in enumerate(groups)}
    return [dict(v, split=mapping[v['group_id']]) for v in videos]


def validate_manifest(manifest, require_holdout=False):
    if manifest.get('evaluation_only') and require_holdout:
        raise ValueError('Evaluation-only data cannot be used as a training/validation dataset')
    videos = manifest['videos']
    ids = {v['video_id']: v for v in videos}
    if len(ids) != len(videos):
        raise ValueError('Duplicate video IDs')
    source_splits, group_splits, video_splits, crop_splits = {}, {}, {}, {}
    video_labels, crop_labels = {}, {}
    for video in videos:
        split = video['split']
        if split not in {'train', 'val', 'test'} or video['label'] not in {0, 1}:
            raise ValueError('Invalid split or label')
        digest = video['video_sha256']
        if digest in video_labels and video_labels[digest] != video['label']:
            raise ValueError('Identical video has conflicting labels')
        video_labels[digest] = video['label']
        for registry, keys in [(source_splits, video['source_ids']),
                               (group_splits, [video['group_id']]),
                               (video_splits, [video['video_sha256']])]:
            for key in keys:
                if key in registry and registry[key] != split:
                    raise ValueError('Source/group/video leakage across splits')
                registry[key] = split
    for record in manifest['samples']:
        video = ids[record['video_id']]
        if any(record[key] != video[key] for key in ['label', 'split', 'group_id']):
            raise ValueError('Crop metadata disagrees with video metadata')
        digest, split = record['crop_sha256'], record['split']
        if digest in crop_splits and crop_splits[digest] != split:
            raise ValueError('Identical crop leaked across splits')
        crop_splits[digest] = split
        if digest in crop_labels and crop_labels[digest] != record['label']:
            raise ValueError('Identical crop has conflicting labels')
        crop_labels[digest] = record['label']
    if manifest.get('evaluation_only'):
        if not videos or any(v['split'] != 'test' for v in videos):
            raise ValueError('Evaluation-only videos must all be assigned to test')
        # Detection failure or a single observed class must remain reportable.
        # Evaluation must not silently require successful crops from both classes.
        return
    expected = ['train', 'val', 'test'] if require_holdout else ['train']
    for split in expected:
        labels = {s['label'] for s in manifest['samples'] if s['split'] == split}
        if labels != {0, 1}:
            raise ValueError(f'{split} needs usable crops from both classes')


class FaceCropDataset(Dataset):
    def __init__(self, manifest_path, split):
        self.manifest_path = Path(manifest_path).resolve()
        self.manifest = json.loads(self.manifest_path.read_text())
        validate_manifest(self.manifest)
        self.split = split
        self.samples = [s for s in self.manifest['samples'] if s['split'] == split]
        self.transform = image_transform()

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = self.samples[index]
        path = (self.manifest_path.parent / sample['crop_path']).resolve()
        if not path.is_relative_to(self.manifest_path.parent):
            raise ValueError('Crop path escapes prepared dataset')
        if hashlib.sha256(path.read_bytes()).hexdigest() != sample['crop_sha256']:
            raise ValueError(f'Crop checksum changed: {path}')
        with Image.open(path) as image:
            tensor = self.transform(image.convert('RGB'))
        return tensor, float(sample['label']), index


def prepare_dataset(root, output, interval=1., threshold=.85, pilot=False, seed=42, max_detection_size=640, evaluation_only=False):
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(f'Choose a new prepared dataset directory: {output}')
    if pilot and evaluation_only:
        raise ValueError('Pilot training and evaluation-only modes are mutually exclusive')
    discovered = discover_videos(root)
    videos = [dict(v, split='test') for v in discovered] if evaluation_only else assign_splits(discovered, pilot=pilot, seed=seed)
    output.mkdir(parents=True)
    detector = create_yunet_detector(score_threshold=threshold)
    samples = []
    for video in videos:
        folder = output / 'crops' / video['video_id'].replace(':', '_')
        count = process_video(video['video_path'], folder, detector, interval, DEFAULT_YUNET_MODEL, max_detection_size)
        preprocessing = json.loads((folder / 'manifest.json').read_text())
        video['saved_faces'] = count
        video['sampled_frames'] = len(preprocessing['frames'])
        video['frames_without_detections'] = sum(not f['detections'] for f in preprocessing['frames'])
        video['preprocessing_manifest'] = (folder / 'manifest.json').relative_to(output).as_posix()
        selected_count = 0
        for frame in preprocessing['frames']:
            valid = [d for d in frame['detections'] if d['crop_status'] == 'saved']
            # FF++ labels the manipulated primary subject, not every background face.
            selected = max(valid, key=lambda d: d['crop_bbox_xywh'][2] * d['crop_bbox_xywh'][3]) if valid else None
            for detection in ([selected] if selected else []):
                path = folder / detection['crop_path']
                samples.append({**{key: video[key] for key in ['video_id', 'label', 'split', 'group_id']},
                                'frame_index': frame['frame_index'],
                                'timestamp_seconds_estimated': frame['timestamp_seconds_estimated'],
                                'crop_path': path.relative_to(output).as_posix(),
                                'crop_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                                'detection_confidence': detection['confidence']})
                selected_count += 1
        video['selected_primary_crops'] = selected_count
        print(video['video_id'], video['split'], 'all crops:', count, 'selected primary crops:', selected_count, flush=True)
    manifest = {'schema_version': 1, 'dataset': 'FaceForensics++', 'compression': 'c23',
                'pilot_training_only': pilot, 'seed': seed, 'interval_seconds': interval,
                'evaluation_only': evaluation_only,
                'detection_threshold': threshold, 'videos': videos, 'samples': samples,
                'detection_input_max_side': max_detection_size,
                'label_convention': {'authentic': 0, 'manipulated': 1},
                'face_selection': 'Largest valid face per sampled frame. Assumes the primary subject is the manipulation target; inspect multiple-face footage before trusting labels.',
                'split_method': 'Reserved final evaluation; all sources assigned to test.' if evaluation_only else
                                'Connected source-ID groups; seeded 60/20/20 split, or all train for explicit pilot. Not official FF++ splits.'}
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    validate_manifest(manifest, require_holdout=not pilot and not evaluation_only)
    return output / 'manifest.json'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--interval', type=float, default=1.)
    parser.add_argument('--threshold', type=float, default=.85)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--max-detection-size', type=int, default=640)
    parser.add_argument('--pilot', action='store_true', help='All data goes to training; no held-out metrics are possible.')
    parser.add_argument('--evaluation-only', action='store_true', help='Assign every video to final evaluation; never use for training.')
    args = parser.parse_args()
    print('Manifest:', prepare_dataset(args.root, args.output, args.interval, args.threshold, args.pilot, args.seed, args.max_detection_size, args.evaluation_only))


if __name__ == '__main__':
    main()
