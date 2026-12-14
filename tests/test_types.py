import numpy as np

from gasflux.types import LayerGrid, SizeModel


def test_layer_grid():
    g = LayerGrid(np.array([3.0, 3.5, 4.0]))
    assert g.n == 2
    np.testing.assert_allclose(g.centres_m, [3.25, 3.75])
    np.testing.assert_allclose(g.thickness_m, [0.5, 0.5])


def test_size_model_interpolates_depth_and_radius():
    m = SizeModel(
        a_eq_m=np.array([1e-3, 2e-3]),
        depth_m=np.array([0.0, 10.0]),
        sigma_bs_m2=np.array([[1.0, 2.0], [3.0, 4.0]]),
        chi=np.ones((2, 2)),
        label="test",
    )
    np.testing.assert_allclose(m.sigma_bs(1.5e-3, 5.0), 2.5)
    assert np.isnan(m.sigma_bs(5e-3, 5.0))
