"""A previous posterior must never be substituted for new photometry."""
import os
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from sncandler import hostsed as h


def photometry(scale=1.):
    f = scale*np.array([40., 60., 80., 90.])
    return pd.DataFrame(dict(band=["decam_g", "decam_r", "decam_z", "wise_w1"],
                             status="ok", fit=True, flux=f, err_total=f*.05))


@pytest.fixture
def backend(monkeypatch):
    """Match the file lookup of Bagpipes 1.3.6 without loading its physical grids."""
    bp = ModuleType("bagpipes")
    models = ModuleType("bagpipes.models")
    stars = ModuleType("bagpipes.models.stellar_model")
    stars.stellar = lambda w: SimpleNamespace(grid=np.ones((len(w), 1, 1)))
    bp.config = SimpleNamespace(age_sampling=np.array([1.e9]))
    bp.utils = SimpleNamespace(working_dir="preexisting")
    bp.paths, bp.sampled = [], []
    bp.fail = False

    def galaxy(name, load, **options):
        data = load(name)
        return SimpleNamespace(ID=name, photometry=np.column_stack([np.arange(len(data)), data]))

    def start(galaxy, info, run, n_posterior):
        assert Path.cwd() == Path(bp.utils.working_dir)
        dest = Path("pipes") / "posterior" / run / (str(galaxy.ID) + ".h5")
        bp.paths.append(dest.resolve())
        loaded = dest.exists()

        def sample(**options):
            os.environ["PYTHONWARNINGS"] = ""
            np.random.random()
            if bp.fail:
                raise RuntimeError("sampling error")
            if not loaded:
                flux = float(galaxy.photometry[0, 1])
                dest.write_text(str(flux))
                bp.sampled.append(flux)
            samples = np.full((n_posterior + 3, 1), float(dest.read_text()))
            # Like Nautilus, deliver an oversized final batch. Bagpipes chooses
            # the requested subset without replacement.
            samples[:3] *= 2.
            result.posterior = SimpleNamespace(samples2d=samples, indices=np.arange(n_posterior)+3)

        model = SimpleNamespace(model_components={"dust": {"Av": 0.}, "continuity": {"metallicity": 1.}})
        model._update_model_components = lambda r: model.model_components.update(flux=r[0])
        result = SimpleNamespace(fit=sample, fitted_model=model)
        return result

    def make_model(components, **kwargs):
        def update(c):
            mass = np.log10(c["flux"]) + 8.
            result.sfh = SimpleNamespace(stellar_mass=mass, formed_mass=mass+.1,
                mass_weighted_age=3., sfr=1., ssfr=-mass, ceh=SimpleNamespace(grid=np.ones((1, 1))))
            result.photometry = c["flux"]*np.array([1., 1.5, 2., 2.25])
        result = SimpleNamespace(update=update)
        return result

    bp.galaxy, bp.fit, bp.model_galaxy = galaxy, start, make_model
    for key, obj in (("bagpipes", bp), ("bagpipes.models", models), ("bagpipes.models.stellar_model", stars)):
        monkeypatch.setitem(sys.modules, key, obj)
    monkeypatch.setattr(h, "grid", lambda: SimpleNamespace(filter=lambda _: (np.arange(4000., 4200.), np.ones(200))))
    return bp


def test_default_same_id_changed_photometry(tmp_path, backend):
    a, _ = h.fit_bagpipes(photometry(), .05, .05, workdir=tmp_path)
    first = backend.paths[0]
    b, _ = h.fit_bagpipes(photometry(4.), .05, .05, workdir=tmp_path)
    assert b["logm_p50"] - a["logm_p50"] == pytest.approx(np.log10(4.))
    assert backend.sampled == [40., 160.]
    assert first != backend.paths[-1]
    assert first.read_text() == "40.0"
    for out, file in zip([a, b], backend.paths):
        assert file.is_relative_to(tmp_path / out["run_folder"])
        assert out["chi2_min"] == pytest.approx(0.)


@pytest.mark.parametrize("fail", [False, True])
def test_process_state_restored(tmp_path, backend, monkeypatch, fail):
    backend.fail = fail
    cwd, root = Path.cwd(), backend.utils.working_dir
    monkeypatch.setenv("PYTHONWARNINGS", "default")
    state = np.random.get_state()
    try:
        if fail:
            with pytest.raises(RuntimeError, match="sampling error"):
                h.fit_bagpipes(photometry(), .05, .05, workdir=tmp_path, n_posterior=7)
        else:
            h.fit_bagpipes(photometry(), .05, .05, workdir=tmp_path, n_posterior=7)
        assert Path.cwd() == cwd
        assert backend.utils.working_dir == root
        assert os.environ["PYTHONWARNINGS"] == "default"
        np.testing.assert_equal(np.random.get_state(), state)
    finally:
        np.random.set_state(state)

def test_existing_results_and_sampler_state_left_alone(tmp_path, backend):
    old = tmp_path / "pipes/posterior/r"
    old.mkdir(parents=True)
    for name in ("host.h5", "host_.h5"):
        (old / name).write_text("21.")
    h.fit_bagpipes(photometry(), .05, .05, workdir=tmp_path)
    assert backend.sampled == [40.]
    assert (old / "host.h5").read_text() == (old / "host_.h5").read_text() == "21."


@pytest.mark.parametrize("key,value", [
    ("run_id", ""), ("run_id", "foo/bar"), ("run_id", r"part\host"),
    ("n_live", 0), ("n_live", 8.2), ("n_posterior", -1), ("n_posterior", True),
    ("limits", "ignore"), ("mass_norm_logsd", -1.), ("mass_norm_logsd", np.nan),
    ("z_cmb", -.05), ("z_cmb", np.inf), ("z_hel", 0.), ("z_hel", np.nan),
])
def test_invalid_input_fails_before_writing(tmp_path, backend, key, value):
    kw = dict(z_hel=.05, z_cmb=.05, workdir=tmp_path)
    kw[key] = value
    with pytest.raises(ValueError, match=key):
        h.fit_bagpipes(photometry(), **kw)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("key,value", [("flux", np.nan), ("err_total", 0.), ("err_total", np.inf)])
def test_invalid_weight_fails_before_sampling(tmp_path, backend, key, value):
    table = photometry()
    table.loc[1, key] = value
    with pytest.raises(ValueError, match="decam_r"):
        h.fit_bagpipes(table, .05, .05, workdir=tmp_path)
    assert not backend.paths


def test_explicit_redshift_and_iteration_selection(tmp_path, backend):
    t = photometry()
    out, _ = h.fit_bagpipes(t, .05, .051, bands=iter(t.band), workdir=tmp_path)
    assert out["z_hel"] == .05 and out["z_cmb"] == .051
    assert out["distance_method"] == "supplied_z_cmb"
    assert out["distance_log_mass_shift"] > 0.


def test_fallback_is_identified_in_summary(tmp_path, backend, monkeypatch):
    monkeypatch.delenv("PYTHONWARNINGS", raising=False)
    out, _ = h.fit_bagpipes(photometry(), .05, workdir=tmp_path)
    assert out["distance_method"] == "heliocentric_fallback"
    assert out["distance_log_mass_shift"] == pytest.approx(0.)
    assert "PYTHONWARNINGS" not in os.environ


def test_requested_posterior_subset_used_for_all_quantities(tmp_path, backend):
    out, draws = h.fit_bagpipes(photometry(), .05, .05, workdir=tmp_path, n_posterior=2)
    assert len(draws) == 2
    assert np.allclose(draws["chi2"], 0.)
    assert out["logm_p50"] == pytest.approx(np.log10(40.) + 8.)
    assert out["n_posterior"] == 2
