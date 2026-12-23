"""A small plugin for the tests: constant formants, one extra field."""

import os
import time

import numpy as np

from ozen.plugins import FormantMethod


class Fake(FormantMethod):
    id = 'fake'
    label = 'Fake'
    description = "constant formants"
    options_tip = "Shift F1"
    dialog_result = None    # what edit_options "chooses"

    def prepare(self, audio_path, options):
        if options.get('slow'):
            time.sleep(1.5)
        return {'base': options.get('base', 500.0), 'of': os.path.basename(audio_path)}

    def prepare_key(self, options):
        return (options.get('base'), options.get('slow'))

    def options_label(self, prepared, options):
        return f"Base {prepared.get('base')}"

    def track(self, audio_path, times, region, settings):
        n = len(times)
        f1 = settings['base'] + settings['shift']
        return ({'F1': np.full(n, f1), 'F2': np.full(n, 1500.0), 'B1': np.full(n, 60.0)},
                {'fake_se': np.full(n, 2.5)})

    def measure(self, audio_path, intervals, display, settings):
        return [{'time': (s + e) / 2, 'label': lab, 'point': '50',
                 'F1': settings['base'] + settings['shift'], 'F2': '', 'F3': '',
                 'B1': 60.0, 'B2': '', 'B3': '', 'F0': ''} for s, e, lab in intervals]

    def settings(self, prepared, options):
        return {'base': prepared.get('base', 0.0), 'shift': options.get('shift', 0.0)}

    def prepared_message(self, prepared):
        return "Fake is ready", 1000

    def edit_options(self, host, options, display):
        return self.dialog_result


def double(x):
    return 2 * x


SEEN = []


def action(host):
    host.run_job(double, 21, on_done=SEEN.append, on_error=lambda m: SEEN.append(m))


def register(ozen):
    ozen.add_formant_method(Fake())
    ozen.add_config('fake', {'a': 1, 'nested': {'b': 2, 'c': 3}})
    ozen.add_overlays(['Fake'], [
        {'key': 'fake_se', 'label': 'Fake SE', 'column': 'se_F1', 'group': 'Fake',
         'field': 'extra:fake_se', 'lo': 0, 'hi': 100, 'beside_formants': 'se'}], source='fake')
    ozen.add_menu_action("&Fake action...", action, 'fake')


def broken(ozen):
    raise RuntimeError("broken on purpose")
