"""The spectrogram widget's overlays."""

import os

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import numpy as np
from PyQt6.QtWidgets import QApplication

from ozen.analysis.acoustic import AcousticFeatures


def test_pitch_is_drawn_whichever_arrives_first():
    app = QApplication.instance() or QApplication([])
    from ozen.visualization.spectrogram import SpectrogramWidget
    t = np.linspace(0, 1, 5)
    nan = {f'F{i}': np.full(5, np.nan) for i in range(1, 5)}
    f = AcousticFeatures(times=t, f0=np.full(5, 200.0), intensity=t, hnr=t, formants=nan,
                         bandwidths={f'B{i}': nan['F1'] for i in range(1, 5)},
                         cog=t, spectral_std=t, skewness=t, kurtosis=t,
                         nasal_murmur_ratio=t, spectral_tilt=t, nasal_ratio=t)
    top = np.linspace(0, 5000, 10)

    def curve(features_first, *axes):
        w = SpectrogramWidget()
        w.set_track_visible('pitch', True)
        if features_first:
            w.set_features(f)
        for freqs in axes:
            w.set_spectrogram(t, freqs, np.random.rand(5, len(freqs)))
        if not features_first:
            w.set_features(f)
        return w._pitch_curve.getData()[1]

    expected = curve(False, top)
    assert np.isfinite(expected).all()
    assert np.allclose(curve(True, top), expected)
    # and it follows the axis when the maximum frequency changes
    assert np.allclose(curve(True, top, top * 2), 2 * expected)
