"""SYNTHETIC small image and spectrum arrays, with and without masks."""
import numpy as np
import pytest

from sncandler import hostspec, imphot, snspec


def test_short_arrays_keep_the_nearest_edge():
    x = np.arange(12, dtype=float).reshape(3, 4)
    ref = np.lib.stride_tricks.sliding_window_view(np.pad(x, 5, mode="edge"), (11, 11))
    np.testing.assert_allclose(imphot._smooth_background(x, 11), np.median(ref, axis=(-2, -1)))
    f = np.array([1., 2., 3., 2., 2.5, 1.1, .5])
    med = np.median(np.lib.stride_tricks.sliding_window_view(np.pad(f, 20, mode="edge"), 41), axis=-1)
    expected = 1.4826 * np.median(np.abs(f - med - np.median(f - med)))
    np.testing.assert_allclose(hostspec.noise_from_scatter(f, rho=()), expected)
    assert np.isnan(hostspec.noise_from_scatter(np.ma.masked_all(20))).all()


def test_synthetic_band_edges_masks_and_shape():
    w = np.linspace(4000., 6000., 501)
    band = ([4000., 5000., 6000.], [0., 1., 0.])
    # Two thin slivers around the peak cannot stand in for a whole triangular passband.
    assert snspec.synth_mag(w[230:270], np.ones(40), band)[2] == "band_not_covered"
    bad = np.abs(w - 5000.) < 120
    assert snspec.synth_mag(w, np.ma.array(np.ones(w.size), mask=bad), band)[2] == "gap_in_band"
    m, e, why = snspec.synth_mag(w, np.ones(w.size), band, np.ma.array(np.ones(w.size), mask=bad))
    assert np.isfinite(m) and np.isnan(e) and not why
    with pytest.raises(ValueError, match="throughput"):
        snspec.synth_mag(w, np.ones(w.size), (band[0], np.ma.array(band[1], mask=[0, 1, 0])))
    with pytest.raises(ValueError, match="spectrum"):
        snspec.synth_mag(w, np.ones((len(w), 1)), band)
