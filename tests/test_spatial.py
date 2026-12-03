import cv2
import numpy as np
from PIL import Image
import pytest
import torch

from src.spatial import SpatialModel, choose_device, load_checkpoint
from src.spatial_data import image_transform, discover_videos, assign_splits, validate_manifest
from src.predict_spatial import aggregate_prediction, predict_video
from src.train_spatial import binary_metrics
from src.download_ffpp_subset import select_pairs
from src.threshold_spatial import choose_threshold

torch.set_num_threads(2)


def example_manifest():
    videos, samples = [], []
    for split, source in [('train', '001'), ('val', '002'), ('test', '003')]:
        for label in [0, 1]:
            key = f'{split}_{label}'
            video = {'video_id': key, 'label': label, 'split': split,
                     'group_id': source, 'source_ids': [source], 'video_sha256': key}
            videos.append(video)
            samples.append({**{k:video[k] for k in ['video_id','label','split','group_id']},
                            'crop_sha256': key})
    return {'videos': videos, 'samples': samples}


def test_split_validation_accepts_independent_groups():
    validate_manifest(example_manifest(), require_holdout=True)


def test_source_leakage_is_rejected_even_with_different_group_names():
    manifest = example_manifest()
    manifest['videos'][2]['source_ids'] = ['001']
    with pytest.raises(ValueError, match='leakage'):
        validate_manifest(manifest, require_holdout=True)


def test_identical_crop_across_splits_is_rejected():
    manifest = example_manifest()
    manifest['samples'][2]['crop_sha256'] = manifest['samples'][0]['crop_sha256']
    with pytest.raises(ValueError, match='crop leaked'):
        validate_manifest(manifest, require_holdout=True)


def test_conflicting_labels_on_identical_crop_are_rejected():
    manifest = example_manifest()
    manifest['samples'][1]['crop_sha256'] = manifest['samples'][0]['crop_sha256']
    with pytest.raises(ValueError, match='conflicting labels'):
        validate_manifest(manifest)


def test_held_out_splits_need_both_classes():
    manifest = example_manifest()
    manifest['samples'] = [s for s in manifest['samples'] if not (s['split'] == 'test' and s['label'] == 1)]
    with pytest.raises(ValueError, match='test needs'):
        validate_manifest(manifest, require_holdout=True)


def test_connected_manipulation_sources_stay_together(tmp_path):
    for relative in ['original_sequences/youtube/c23/videos/001.mp4',
                     'manipulated_sequences/Deepfakes/c23/videos/001_002.mp4',
                     'manipulated_sequences/Deepfakes/c23/videos/002_003.mp4']:
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(relative.encode())
    videos = discover_videos(tmp_path)
    assert {v['group_id'] for v in videos} == {'source_001_002_003'}
    assert all(v['split'] == 'train' for v in assign_splits(videos, pilot=True))
    with pytest.raises(ValueError, match='five independent'):
        assign_splits(videos)


def test_imagenet_normalization_is_rgb_and_applied_once():
    image = Image.fromarray(np.full((224,224,3), [255,0,0], dtype=np.uint8))
    tensor = image_transform()(image)
    assert tensor.shape == (3,224,224)
    torch.testing.assert_close(tensor[:,0,0], torch.tensor([(1-.485)/.229, - .456/.224, - .406/.225]))


def test_model_shape_gradients_and_frozen_encoder():
    torch.manual_seed(42)
    model = SpatialModel(pretrained=False)
    model.train()
    assert not model.encoder.training
    before = model.classifier.weight.detach().clone()
    batchnorm_before = model.encoder.bn1.running_mean.clone()
    optimizer = torch.optim.AdamW(model.classifier.parameters(), lr=.01)
    images = torch.rand(2,3,224,224)
    embeddings = model.encode(images)
    assert embeddings.shape == (2,512)
    logits = model(images)
    assert logits.shape == (2,) and torch.isfinite(logits).all()
    loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, torch.tensor([0.,1.]))
    loss.backward()
    assert torch.isfinite(model.classifier.weight.grad).all()
    assert all(p.grad is None for p in model.encoder.parameters())
    optimizer.step()
    assert not torch.equal(before, model.classifier.weight)
    torch.testing.assert_close(batchnorm_before, model.encoder.bn1.running_mean)


@pytest.fixture
def pilot_checkpoint(tmp_path):
    torch.manual_seed(1)
    model = SpatialModel(pretrained=False).eval()
    path = tmp_path / 'pilot.pt'
    torch.save({'schema_version':1, 'architecture':'resnet18_frozen_imagenet_linear',
                'model_state_dict': model.state_dict(), 'epoch':0,
                'pilot_training_only': True, 'decision_threshold':.5,
                'detector': {'score_threshold':.85, 'interval_seconds':1}}, path)
    return path, model


def test_checkpoint_reload_preserves_predictions(pilot_checkpoint):
    path, original = pilot_checkpoint
    loaded, _ = load_checkpoint(path, torch.device('cpu'))
    images = torch.rand(1,3,224,224)
    with torch.no_grad():
        torch.testing.assert_close(original(images), loaded(images), rtol=0, atol=0)


def test_no_face_video_never_gets_a_prediction(tmp_path, pilot_checkpoint):
    checkpoint, _ = pilot_checkpoint
    video = tmp_path / 'blank.avi'
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'MJPG'), 4, (64,64))
    assert writer.isOpened()
    try:
        for _ in range(9):
            writer.write(np.zeros((64,64,3),dtype=np.uint8))
    finally:
        writer.release()
    result = predict_video(video, checkpoint, torch.device('cpu'))
    assert result['processing_status'] == 'no_usable_faces'
    assert result['prediction'] == 'inconclusive'
    assert result['spatial_score'] is None
    assert result['valid_frames'] == 0
    assert len(result['frames']) == 3


def test_pilot_scores_stay_inconclusive():
    result = aggregate_prediction([.99,.95], pilot=True)
    assert result['prediction'] == 'inconclusive'
    assert result['status'] == 'pilot_unvalidated'
    assert result['provisional_threshold_label'] == 'manipulated'
    assert aggregate_prediction([])['spatial_score'] is None
    with pytest.raises(ValueError):
        aggregate_prediction([float('nan')])


def test_metrics_distinguish_missing_auc_and_missing_data():
    metrics = binary_metrics([0,1], [.1,.9])
    assert metrics['confusion_matrix_true_rows_predicted_columns_0_1'] == [[1,0],[0,1]]
    assert metrics['roc_auc'] == 1.
    assert binary_metrics([0], [.1])['roc_auc'] is None
    assert binary_metrics([], [])['status'] == 'unavailable'


def test_unavailable_accelerator_is_not_silently_used():
    if not torch.backends.mps.is_available():
        with pytest.raises(RuntimeError, match='MPS'):
            choose_device('mps')


def test_download_selection_excludes_seen_sources_and_overlapping_pairs():
    pairs = [['001','002'], ['002','003'], ['003','004'], ['005','006'],
             ['007','008'], ['585','599'], ['009','010'], ['011','012']]
    selected = select_pairs(pairs, 5, {'585','599'}, seed=42)
    sources = [source for pair in selected for source in pair]
    assert len(sources) == len(set(sources)) == 10
    assert not set(sources) & {'585','599'}
    assert selected == select_pairs(pairs, 5, {'585','599'}, seed=42)


def test_download_selection_rejects_unusable_source_lists():
    with pytest.raises(ValueError, match='independent source pairs'):
        select_pairs([['001','002'], ['002','003']], 2, set(), seed=42)
    with pytest.raises(ValueError, match='source-pair format'):
        select_pairs([['../invalid','002']], 1, set(), seed=42)


def test_last_block_training_changes_only_intended_layers():
    model = SpatialModel(pretrained=False, fine_tune_last_block=True).train()
    assert model.encoder.layer4.training
    assert all(not module.training for module in model.encoder.modules() if isinstance(module, torch.nn.BatchNorm2d))
    frozen_before = model.encoder.layer1[0].conv1.weight.detach().clone()
    trainable_before = model.encoder.layer4[0].conv1.weight.detach().clone()
    bn_before = model.encoder.layer4[0].bn1.running_mean.detach().clone()
    images = torch.rand(2,3,224,224)
    with torch.no_grad():
        prefix = model.encode_prefix(images)
        direct = model(images)
        cached = model.forward_from_prefix(prefix)
    torch.testing.assert_close(direct, cached)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)
    loss = torch.nn.functional.binary_cross_entropy_with_logits(model.forward_from_prefix(prefix), torch.tensor([0.,1.]))
    loss.backward()
    assert all(p.grad is None for name,p in model.encoder.named_parameters() if not name.startswith('layer4.'))
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.encoder.layer4.parameters())
    optimizer.step()
    torch.testing.assert_close(frozen_before, model.encoder.layer1[0].conv1.weight, rtol=0, atol=0)
    torch.testing.assert_close(bn_before, model.encoder.layer4[0].bn1.running_mean, rtol=0, atol=0)
    assert not torch.equal(trainable_before, model.encoder.layer4[0].conv1.weight)


def test_last_block_checkpoint_reload(tmp_path):
    original = SpatialModel(pretrained=False, fine_tune_last_block=True).eval()
    path = tmp_path / 'last_block.pt'
    torch.save({'schema_version':1,'architecture':'resnet18_layer4_imagenet_linear',
                'model_state_dict':original.state_dict()}, path)
    loaded, _ = load_checkpoint(path, torch.device('cpu'))
    assert loaded.fine_tune_last_block
    images = torch.rand(1,3,224,224)
    with torch.no_grad():
        torch.testing.assert_close(original(images), loaded(images), rtol=0, atol=0)


def test_validation_threshold_finds_separator_and_rejects_bad_scores():
    rows = [{'video_id':str(i),'label':label,'score':score,'crops':4}
            for i,(label,score) in enumerate([(0,.2),(0,.3),(1,.35),(1,.4)])]
    selected,_ = choose_threshold(rows)
    assert selected['threshold'] == pytest.approx(.325)
    assert selected['metrics']['accuracy'] == 1.
    rows[0]['score'] = float('nan')
    with pytest.raises(ValueError, match='finite scores'):
        choose_threshold(rows)


def test_threshold_accuracy_tie_prefers_fewer_false_positives():
    rows = [{'video_id':str(i),'label':label,'score':score,'crops':4}
            for i,(label,score) in enumerate([(0,.2),(1,.4),(0,.6),(1,.8)])]
    selected,_ = choose_threshold(rows)
    assert selected['threshold'] == pytest.approx(.7)
    assert selected['metrics']['accuracy'] == .75
    assert selected['false_positives'] == 0


def test_final_evaluation_data_cannot_be_used_as_training_data():
    manifest = example_manifest()
    manifest['evaluation_only'] = True
    for v in manifest['videos']:v['split'] = 'test'
    for s in manifest['samples']:s['split'] = 'test'
    validate_manifest(manifest)
    with pytest.raises(ValueError, match='Evaluation-only'):
        validate_manifest(manifest, require_holdout=True)
