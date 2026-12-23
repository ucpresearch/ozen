"""The overlay registry (ozen/visualization/overlays.json) is well-formed."""

import numpy as np

from ozen.analysis.acoustic import AcousticFeatures
from ozen.visualization import overlays as reg


def _features(n=5, extra=None):
    z = np.arange(n, dtype=float)
    return AcousticFeatures(
        times=z / 100, f0=z + 100, intensity=z + 60, hnr=z,
        formants={k: z + 500 * i for i, k in enumerate(('F1', 'F2', 'F3', 'F4'), 1)},
        bandwidths={k: z + 50 for k in ('B1', 'B2', 'B3', 'B4')},
        cog=z, spectral_std=z, skewness=z, kurtosis=z,
        nasal_murmur_ratio=z / 10, spectral_tilt=z, nasal_ratio=z,
        extra=extra or {},
    )


def test_keys_unique_and_groups_known():
    specs = reg.all_overlays()
    assert len({s.key for s in specs}) == len(specs)
    assert {s.group for s in specs} <= set(reg.groups())


def test_one_column_per_field():
    for s in reg.all_overlays():
        assert len(s.columns) == len(s.fields), s.key


def test_linear_ranges_are_ordered():
    for s in reg.all_overlays():
        if s.scale == 'linear':
            assert s.lo < s.hi, s.key


def test_pinned_are_the_basics():
    assert [s.key for s in reg.all_overlays() if s.pinned] == ['pitch', 'formants', 'intensity']


def test_built_in_overlays_are_always_available():
    f = _features()
    for s in reg.all_overlays():
        if s.source == 'praatfan':
            assert s.available(f) and s.available(None) and not s.needs_method, s.key


def test_values_at_keeps_legacy_column_names():
    v = reg.values_at(_features(), 2)
    assert {'Pitch', 'F1', 'F4', 'Intensity', 'HNR', 'CoG', 'Tilt', 'A1-P0', 'Nasal'} <= set(v)
    assert v['F2'] == 1002


def test_columns_follow_registry_order():
    cols = reg.columns_for({'hnr': True, 'pitch': True})
    assert cols == ['Pitch', 'HNR']


def test_linear_mapping_matches_legacy_formulas():
    hnr = reg.get('hnr')
    # legacy: (v + 10) / 50 * range + start
    assert hnr.to_screen(np.array([15.0]), 0, 5000)[0] == (15 + 10) / 50 * 5000
    nmr = reg.get('nasal_murmur')
    assert nmr.to_screen(np.array([0.4]), 0, 5000)[0] == 0.4 * 5000


def test_smoothed_twins_switch_columns():
    f = _features()
    bw = reg.get('bandwidths')
    assert not bw.is_smoothed(f)
    f.extra.update({f'B{i}_smooth': np.full(5, 7.0) for i in (1, 2, 3)})
    assert bw.resolved(f)[1] == ('B1_smooth', 'B2_smooth', 'B3_smooth')
    assert reg.values_at(f, 0)['B3_smooth'] == 7.0
    assert reg.columns_for({'bandwidths': True}, f) == ['B1_smooth', 'B2_smooth', 'B3_smooth']


def test_one_gap_flag_per_field():
    for s in reg.all_overlays():
        assert not s.gaps or len(s.gaps) == len(s.fields), s.key


def test_bandwidth_line_breaks_at_bound_but_values_stay():
    bw = reg.get('bandwidths')
    # Burg bandwidths carry no flags: drawn as they are.
    f = _features()
    assert all(np.array_equal(a, d) for a, d in zip(bw.arrays(f), bw.drawn(f)))
    flags = {f'B{i}_at_bound': np.zeros(5) for i in (1, 2, 3)}
    flags['B2_at_bound'][[1, 3]] = 1.0
    f = _features(extra=flags)
    drawn = bw.drawn(f)
    assert np.isnan(drawn[1][[1, 3]]).all() and np.isfinite(drawn[1][[0, 2, 4]]).all()
    assert np.isfinite(drawn[0]).all()
    # Hover / Ctrl+C keep the pinned value.
    assert reg.values_at(f, 1)['B2'] == 51
    # The smoothed twins break at the same frames.
    f.extra.update({f'B{i}_smooth': np.full(5, 7.0) for i in (1, 2, 3)})
    assert np.isnan(bw.drawn(f)[1][[1, 3]]).all()


def test_gap_flags_are_among_the_extra_fields():
    assert {'B1_at_bound', 'B2_at_bound', 'B3_at_bound'} <= set(reg.extra_fields())
