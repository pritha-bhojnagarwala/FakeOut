import numpy as np
from src.lip_audio import alignment_features


def test_constant_speech_or_mouth_is_not_scored():
    t = np.arange(30)*.1
    assert alignment_features(np.ones(30), np.sin(t)**2) is None
    assert alignment_features(np.sin(t)**2, np.zeros(30)) is None


def test_alignment_features_preserve_the_relative_timing_peak():
    t = np.arange(40)*.1
    mouth = np.sin(5*t)**2*.2+.05
    aligned = alignment_features(mouth, mouth)
    assert aligned.shape == (19,)
    assert np.argmax(aligned[:11]) == 5
    delayed = np.r_[mouth[:1].repeat(2), mouth[:-2]]
    shifted = alignment_features(mouth, delayed)
    assert np.argmax(shifted[:11]) != 5
    assert np.isfinite(shifted).all()
