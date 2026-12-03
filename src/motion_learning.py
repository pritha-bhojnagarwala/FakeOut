"""Small named motion heads with source-separated selection and reusable inference."""
from collections import Counter

import numpy as np
from scipy.special import expit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn


SEQUENCE_COLUMNS = {
    'blinking': [0, 1], 'lips': [2, 3],
    'gaze': [4, 5, 9, 10, 11],
    'head_face': list(range(9, 42)),
    'expression': [0, 1, 2, 6, 7],
    'shape': list(range(12, 42)),
    'smoothness': list(range(9))+list(range(12, 42)),
    'occlusion': list(range(42, 47)),
}


def loss_weights(owners):
    """Half genuine, equal fake methods; genuine domains share negative mass."""
    counts = Counter(r['video_id'] for r in owners)
    videos = {r['video_id']: r for r in owners}
    def category(row):
        return ('real', row.get('domain', 'FF++')) if row['label'] == 0 else ('fake', row['manipulation_type'])
    categories = Counter(category(row) for row in videos.values())
    domains = sum(key[0] == 'real' for key in categories)
    methods = sum(key[0] == 'fake' for key in categories)
    if not domains or methods != 4:
        raise ValueError('Training requires authentic videos and all four fake methods')
    return np.array([len(owners)*.5/(domains if r['label'] == 0 else methods)/
        categories[category(r)]/counts[r['video_id']] for r in owners], dtype='float32')


class SequenceHead(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.features = nn.Sequential(nn.Conv1d(channels, 12, 3, padding=1), nn.ReLU(),
            nn.Conv1d(12, 12, 3, padding=2, dilation=2), nn.ReLU())
        self.head = nn.Linear(24, 1)

    def forward(self, values):
        values = self.features(values.transpose(1, 2))
        return self.head(torch.cat((values.mean(-1), values.amax(-1)), dim=1)).squeeze(1)


def fit(name, x, sequences, owners, key, seed=2026):
    weights = loss_weights(owners)
    labels = np.array([r['label'] for r in owners], dtype='float32')
    if name == 'sequence_tcn':
        torch.manual_seed(seed); torch.set_num_threads(1)
        columns = SEQUENCE_COLUMNS[key]
        values = sequences[:, :, columns].astype('float32')
        # Each video's windows have equal total weight in normalization and loss.
        mean = np.average(values.mean(1), axis=0, weights=weights)
        second = np.average((values**2).mean(1), axis=0, weights=weights)
        scale = np.sqrt(np.maximum(second-mean**2, 1e-8))
        values = torch.from_numpy(np.clip((values-mean)/scale, -10, 10).astype('float32'))
        target, mass = torch.from_numpy(labels), torch.from_numpy(weights)
        model = SequenceHead(len(columns))
        optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.001)
        generator = torch.Generator().manual_seed(seed)
        model.train()
        for _ in range(12):
            for ids in torch.randperm(len(values), generator=generator).split(256):
                optimizer.zero_grad(set_to_none=True)
                logits = model(values[ids])
                loss = (nn.functional.binary_cross_entropy_with_logits(logits, target[ids], reduction='none')*mass[ids]).mean()
                if not torch.isfinite(loss):
                    raise ValueError('Nonfinite temporal training loss')
                loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 5.)
                optimizer.step()
        return {'kind': name, 'columns': columns, 'mean': mean, 'scale': scale,
                'state': {k: v.detach().numpy() for k, v in model.state_dict().items()}}
    if name == 'logistic':
        scaler = StandardScaler().fit(x, sample_weight=weights)
        classifier = LogisticRegression(C=.1, max_iter=1000).fit(scaler.transform(x), labels, sample_weight=weights)
        if classifier.n_iter_[0] >= 1000:
            raise ValueError('Logistic model did not converge')
    else:
        leaves = int(name.split('_')[-1])
        scaler = None
        classifier = HistGradientBoostingClassifier(max_iter=150, max_leaf_nodes=leaves,
            min_samples_leaf=80, learning_rate=.1, l2_regularization=10.,
            early_stopping=False, random_state=seed).fit(x, labels, sample_weight=weights)
    return {'kind': name, 'scaler': scaler, 'classifier': classifier}


def predict(model, x, sequences=None):
    if model['kind'] == 'sequence_tcn':
        network = SequenceHead(len(model['columns']))
        network.load_state_dict({k: torch.from_numpy(v) for k, v in model['state'].items()})
        network.eval()
        values = np.clip((sequences[:, :, model['columns']]-model['mean'])/model['scale'], -10, 10).astype('float32')
        with torch.inference_mode():
            return np.concatenate([network(chunk).sigmoid().numpy() for chunk in torch.from_numpy(values).split(256)])
    values = model['scaler'].transform(x) if model['scaler'] is not None else x
    return model['classifier'].predict_proba(values)[:, 1]


def balanced_bce(rows):
    negative_domains = sorted({r.get('domain', 'FF++') for r in rows if r['label'] == 0})
    if negative_domains == ['FF++']:
        # Preserve the original single-domain selection definition exactly.
        losses = []
        for label in (0, 1):
            scores = np.clip([r['score'] for r in rows if r['label'] == label], 1e-7, 1-1e-7)
            losses.append(float(-np.log(scores if label else 1-scores).mean()))
        return float(np.mean(losses))
    methods = sorted({r['manipulation_type'] for r in rows if r['label'] == 1})
    negatives = []
    for domain in negative_domains:
        scores = np.clip([r['score'] for r in rows if r['label'] == 0 and r.get('domain', 'FF++') == domain], 1e-7, 1-1e-7)
        negatives.append(float(-np.log(1-scores).mean()))
    positives = []
    for method in methods:
        scores = np.clip([r['score'] for r in rows if r['label'] == 1 and r['manipulation_type'] == method], 1e-7, 1-1e-7)
        positives.append(float(-np.log(scores).mean()))
    return .5*float(np.mean(negatives))+.5*float(np.mean(positives))
