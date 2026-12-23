"""Plugins (ozen/plugins.py), run in a process of their own.

Plugins load once per process and add to the overlay registry, so each test
starts Python afresh with ``$OZEN_PLUGINS`` set.
"""

import os
import subprocess
import sys
import tempfile
import textwrap
import wave
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).parent

WINDOW = '''
import sys, time
from PyQt6.QtWidgets import QApplication
app = QApplication([])
from ozen.ui.main_window import MainWindow
MainWindow._load_overlay_visibility = lambda self: {
    k: k in ('pitch', 'formants', 'fake_se') for k in
    __import__('ozen.visualization.overlays', fromlist=['x']).keys()}

def wait(ok, seconds=60):
    end = time.time() + seconds
    while not ok():
        assert time.time() < end, "timed out"
        app.processEvents()
        time.sleep(0.01)

w = MainWindow()
def ready():
    f = w._features
    return f is not None and not w.review_analysis_busy() and w._speaker_params is not None
'''


def run(code: str, plugins: str, *args):
    env = {**os.environ, 'OZEN_PLUGINS': plugins, 'QT_QPA_PLATFORM': 'offscreen',
           'PYTHONPATH': os.pathsep.join(filter(None, [
               str(HERE), str(HERE.parent), os.environ.get('PYTHONPATH')]))}
    with tempfile.TemporaryDirectory() as home:      # not the user's settings
        r = subprocess.run([sys.executable, '-c', textwrap.dedent(code), *map(str, args)],
                           env={**env, 'XDG_CONFIG_HOME': home}, cwd=home,
                           capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stdout + r.stderr
    return r.stdout + r.stderr


@pytest.fixture
def wav(tmp_path):
    path = tmp_path / 'a.wav'
    t = np.arange(int(16000 * 1.2)) / 16000
    x = sum(np.sin(2 * np.pi * 120 * k * t) / k for k in range(1, 20))
    with wave.open(str(path), 'wb') as f:
        f.setnchannels(1), f.setsampwidth(2), f.setframerate(16000)
        f.writeframes((x / abs(x).max() * 20000).astype('<i2').tobytes())
    return path


def test_registering():
    run('''
        from ozen.plugins import load_plugins, formant_methods, get_method
        from ozen.visualization import overlays as reg
        from ozen.config import config, reload_config
        config['fake'] = {'nested': {'b': 9}}
        p = load_plugins()
        assert load_plugins() is p
        assert [m.id for m in formant_methods()] == ['fake']
        assert config['fake'] == {'a': 1, 'nested': {'b': 9, 'c': 3}}
        reload_config()
        assert config['fake'] == {'a': 1, 'nested': {'b': 2, 'c': 3}}
        s = reg.get('fake_se')
        assert s.needs_method and s.method_label == 'Fake' and reg.groups()[-1] == 'Fake'
        assert 'fake_se' in reg.extra_fields() and not s.available(None)
        for bad in (lambda: p.add_formant_method(get_method('fake')), lambda: get_method('nope'),
                    lambda: reg.register([], [{'key': 'fake_se', 'label': 'x', 'group': 'Fake', 'column': 'x', 'field': 'f0'}], 'z', 'Z'),
                    lambda: reg.register([], [{'key': 'new', 'label': 'x', 'group': 'Nowhere', 'column': 'x', 'field': 'f0'}], 'z', 'Z')):
            try: bad()
            except ValueError: pass
            else: raise AssertionError
        assert 'new' not in reg.keys()
    ''', 'fake_method:register')


def test_a_broken_plugin_is_left_out():
    out = run('''
        from ozen.plugins import formant_methods
        assert [m.id for m in formant_methods()] == ['fake']
    ''', 'fake_method:broken,no_such_module:x,fake_method:register')
    assert "'fake_method:broken' was not loaded: broken on purpose" in out
    assert "'no_such_module:x' was not loaded" in out


def test_extract_features(wav):
    run('''
        import sys, numpy as np
        from ozen.analysis.acoustic import extract_features, estimate_speaker_params
        assert estimate_speaker_params(sys.argv[1])['prepared'] == {'fake': {'base': 500.0, 'of': 'a.wav'}}
        assert estimate_speaker_params(sys.argv[1], method_options={'fake': {'base': 9.0}})['prepared']['fake']['base'] == 9.0
        f = extract_features(sys.argv[1], formant_method='fake',
                             method_settings={'base': 500.0, 'shift': 10.0})
        assert (f.formants['F1'] == 510).all() and np.isnan(f.formants['F3']).all()
        assert (f.extra['fake_se'] == 2.5).all() and np.isfinite(f.f0).any()
        assert extract_features(sys.argv[1]).extra == {}
    ''', 'fake_method:register', wav)


def test_window_without_plugins(wav):
    run(WINDOW + '''
assert w._formant_method() == 'burg' and not hasattr(w, '_formant_method_combo')
w._load_audio_file(sys.argv[1])
wait(lambda: w._features is not None and not w.review_analysis_busy())
assert w._speaker_params is None
w.close()
sys.stdout.flush(), sys.stderr.flush()
import os; os._exit(0)    # as Ozen itself leaves
''', '', wav)


def test_window_with_a_method(wav):
    run(WINDOW + '''
import numpy as np, fake_method
from ozen.plugins import get_method
w._load_audio_file(sys.argv[1])
wait(ready)
assert not np.allclose(np.nan_to_num(w._features.formants['F1']), 500)
combo = w._formant_method_combo
assert [combo.itemText(i) for i in range(combo.count())] == ['Burg', 'Fake']

combo.setCurrentText('Fake')
wait(lambda: ready() and (w._features.formants['F1'] == 500).all())
assert w._method_options_btn.isEnabled()
t = float(w._features.times[20])
assert w._spectrogram._get_acoustic_values_at_time(t)['F1'] == '500 Hz (bw:60, se:2.5)'

# options reach the method, and change what is on screen
get_method('fake').dialog_result = ({'shift': 25.0}, None)
w._method_options_btn.click()
wait(lambda: ready() and (w._features.formants['F1'] == 525).all())

# an option the whole-file pass depends on: it runs again, first
assert w._method_options_btn.text() == 'Base 500.0'
get_method('fake').dialog_result = ({'shift': 25.0, 'base': 600.0}, None)
w._method_options_btn.click()
wait(lambda: ready() and (w._features.formants['F1'] == 625).all())
assert w._method_options_btn.text() == 'Base 600.0'

# another recording, opened while the first one's pass is still running,
# waits for its own
get_method('fake').dialog_result = ({'slow': True}, None)
w._method_options_btn.click()
import shutil
other = sys.argv[1].replace('a.wav', 'b.wav')
shutil.copy(sys.argv[1], other)
w._load_audio_file(other)
wait(ready)
assert w._prepared('fake')['of'] == 'b.wav' and w._method_options == {}
wait(lambda: not w._plugin_jobs)
assert w._prepared('fake')['of'] == 'b.wav'
get_method('fake').dialog_result = ({'shift': 25.0}, None)
w._method_options_btn.click()
wait(lambda: ready() and (w._features.formants['F1'] == 525).all())

# points only: sparse values on the tier's intervals
tier = w._annotations.get_tiers()[0]
tier.add_boundary(0.4), tier.add_boundary(0.8)
tier.set_interval_text(1, 'a')
get_method('fake').dialog_result = ({'shift': 25.0}, {'tier': tier.name})
w._method_options_btn.click()
def sparse():
    f1 = w._features.formants['F1']
    return ready() and np.isfinite(f1).sum() == 1 and np.nanmax(f1) == 525
wait(lambda: sparse() and w._spectrogram._vowel_rows)
assert [r['label'] for r in w._spectrogram._vowel_rows] == ['a']

# Burg ignores them
combo.setCurrentText('Burg')
wait(lambda: ready() and np.isfinite(w._features.formants['F1']).sum() > 5)
assert w._spectrogram._vowel_rows is None

# the menu item, with work in a worker process
items = [a for m in w.menuBar().actions() for a in m.menu().actions()]
next(a for a in items if a.text() == '&Fake action...').trigger()
wait(lambda: fake_method.SEEN)
assert fake_method.SEEN == [42]
wait(lambda: not w._plugin_jobs)
w.close()
sys.stdout.flush(), sys.stderr.flush()
import os; os._exit(0)    # as Ozen itself leaves
''', 'fake_method:register', wav)
