"""Tests for FoKL.evaluate draw selection ('draw_idx', the 'draws' alias, and burn-in handling).

Uses synthetic data so it runs without the CSV files in this folder.
"""
import matplotlib
matplotlib.use("Agg")  # no windows during tests
import matplotlib.pyplot as plt
import numpy as np
import pytest

from FoKL import FoKLRoutines


def _fitted(seed=0, update=False):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, 1, (80, 2))
    y = 1 + 2 * x[:, 0] - x[:, 1] + rng.normal(0, 0.05, 80)
    model = FoKLRoutines.FoKL(burnin=40, draws=60, UserWarnings=False, ConsoleOutput=False)
    np.random.seed(seed)
    model.fit(x, y, clean=True)
    return model, x


def test_explicit_draw_idx_is_repeatable_and_stateless():
    model, x = _fitted()
    idx = np.arange(10, 50)
    first = model.evaluate(x[:5], draw_idx=idx)
    second = model.evaluate(x[:5], draw_idx=idx)
    assert np.array_equal(first, second)
    assert not hasattr(model, "setnos") or model.setnos is None  # no cached draw selection on the model


def test_different_draw_counts_work_in_any_order():
    # Regression: the old cached random selection raised IndexError when a later call asked for more draws.
    model, x = _fitted()
    model.evaluate(x[:5], draw_idx=np.arange(0, 20))
    model.evaluate(x[:5], draw_idx=np.arange(0, 60))  # must not raise


def test_draws_alias_selects_the_last_rows():
    model, x = _fitted()
    by_alias = model.evaluate(x[:5], draws=30)
    by_index = model.evaluate(x[:5], draw_idx=np.arange(model.betas.shape[0] - 30, model.betas.shape[0]))
    assert np.array_equal(by_alias, by_index)


def test_invalid_draw_selections_raise():
    model, x = _fitted()
    with pytest.raises(ValueError, match="not both"):
        model.evaluate(x[:5], draw_idx=np.arange(5), draws=5)
    with pytest.raises(ValueError, match="between 0 and"):
        model.evaluate(x[:5], draw_idx=np.array([0, 10_000]))
    with pytest.raises(ValueError, match="draws must be"):
        model.evaluate(x[:5], draws=10_000)


def test_update_model_default_drops_burn_in():
    # The update sampler keeps burn-in draws in 'betas', so the default selection must skip the first 'burnin' rows.
    base, x = _fitted(seed=1)
    upd = FoKLRoutines.FoKL(burnin=40, draws=60, UserWarnings=False, ConsoleOutput=False, update=True, built=True,
                            burn=10)
    upd.betas = base.betas
    upd.built = True
    np.random.seed(2)
    upd.fit(x[:60], np.asarray(1 + 2 * x[:60, 0] - x[:60, 1]), clean=True)
    assert upd.betas.shape[0] == 100  # burn-in + draws, all kept
    default = upd.evaluate(x[:5])
    explicit = upd.evaluate(x[:5], draw_idx=np.arange(40, 100))
    assert np.array_equal(default, explicit)


def test_plot_variants_draw_without_error():
    model, x = _fitted()
    plt.close("all")
    model.plot()
    model.plot(sort=True)
    model.plot(xaxis=0, xlabel="x")
    model.plot(data=False, bounds=False)
    model.plot(draw_idx=np.arange(20, 60))
    assert len(plt.get_fignums()) == 5
    plt.close("all")


def test_rmse_is_root_mean_squared_error_of_the_mean():
    model, x = _fitted()
    mean = model.evaluate(model.inputs)
    expected = np.sqrt(np.mean((np.ravel(mean) - np.ravel(model.data)) ** 2))
    assert np.isclose(model.rmse(), expected)
    assert model.rmse(data=False) is None
