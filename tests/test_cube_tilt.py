"""Synthetic, highly sheared pixels with a narrow sky PSF."""
import numpy as np
import pytest
from sncandler import _spatial


@pytest.mark.parametrize("ratio,sigma,theta", [
    (.114541657830452, .0163566575789125, 1.50923870701296),
    (.108532212839069, .551605869126378, 1.42433451693708),
    (.10109069125476, .180225908539288, .0837027530029748),
    (.0523553278681692, .0406281442600578, 1.04943582584875),
    (.0635817263946101, .0257067556820899, 1.15880065780903),
    (.0779080061570405, .032289357605879, 1.86128503952411),
])
def test_narrow_subpixel_on_tilted_grid(ratio, sigma, theta):
    u, v = np.cos(theta), np.sin(theta)
    j = np.linalg.inv([[u, -ratio*v], [v, ratio*u]])
    w, geometric, cov = _spatial.weights((61, 61), 30., 30., j, .11, sigma)
    assert geometric == pytest.approx(1., abs=1.e-11)
    assert cov == pytest.approx(1., abs=1.e-11)
    assert (w >= 0).all()
    np.testing.assert_allclose(w, w[::-1, ::-1], atol=1.e-14)
    # The original aperture fits completely inside the central pixel.
    y, x = np.mgrid[-30:31, -30:31]
    sky = j @ np.array([x.ravel(), y.ravel()])
    second = (sky*w.ravel()) @ sky.T / w.sum()
    np.testing.assert_allclose(second/sigma**2, np.eye(2), atol=2.e-8)
