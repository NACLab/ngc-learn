"""
Unit tests for the spike-train analysis metrics in
`ngclearn/utils/metric_utils.py`.

These tests check the Fano factor, firing rate, workload entropy
(lifetime sparsity), and breadth-of-tuning-curve (BTC) measurement
routines against analytically computable expected values on small,
deterministic spike trains and spike-count matrices.
"""
import pytest
from jax import numpy as jnp

from ngclearn.utils.metric_utils import (
    measure_ACC,
    measure_breadthOfTuningCurve,
    measure_fanoFactor,
    measure_firingRate,
    measure_gaussian_KLD,
    measure_workload_entropy,
)


def _alternating_train(n_steps=10):
    """Builds an (n_steps x 1) spike train alternating 1, 0, 1, 0, ..."""
    return jnp.tile(jnp.array([[1.0], [0.0]]), (n_steps // 2, 1))


## ---------------------------------------------------------------------
## measure_firingRate
## ---------------------------------------------------------------------

def test_firing_rate_of_constant_train_is_one():
    """A neuron that spikes at every time step has a firing rate of 1.0."""
    spikes = jnp.ones((10, 3))
    rate = measure_firingRate(spikes)
    assert jnp.allclose(rate, 1.0)


def test_firing_rate_of_alternating_train_is_one_half():
    """A neuron that spikes every other step has a firing rate of 0.5."""
    spikes = _alternating_train(10)
    rate = measure_firingRate(spikes)
    assert jnp.allclose(rate, 0.5)


def test_firing_rate_preserve_batch_returns_per_neuron_vector():
    """With preserve_batch=True, one firing rate per neuron is returned."""
    spikes = jnp.concatenate((jnp.ones((10, 1)), _alternating_train(10)), axis=1)
    rates = measure_firingRate(spikes, preserve_batch=True)
    assert rates.shape == (1, 2)
    assert jnp.allclose(rates, jnp.array([[1.0, 0.5]]))


## ---------------------------------------------------------------------
## measure_fanoFactor
## ---------------------------------------------------------------------

def test_fano_factor_of_constant_train_is_zero():
    """A constant (all-ones) spike train has zero variance, so Fano = 0."""
    spikes = jnp.ones((10, 3))
    fano = measure_fanoFactor(spikes)
    assert jnp.allclose(fano, 0.0)


def test_fano_factor_of_alternating_train_is_one_half():
    """For [1,0,1,0,...]: mean = 0.5 and variance = 0.25, so Fano = 0.5."""
    spikes = _alternating_train(10)
    fano = measure_fanoFactor(spikes)
    assert jnp.allclose(fano, 0.5)


def test_fano_factor_preserve_batch_returns_per_neuron_vector():
    """With preserve_batch=True, one Fano factor per neuron is returned."""
    spikes = jnp.concatenate((jnp.ones((10, 1)), _alternating_train(10)), axis=1)
    fano = measure_fanoFactor(spikes, preserve_batch=True)
    assert fano.shape == (1, 2)
    assert jnp.allclose(fano, jnp.array([[0.0, 0.5]]))


## ---------------------------------------------------------------------
## measure_workload_entropy
## ---------------------------------------------------------------------

def test_workload_entropy_of_uniform_counts_is_log2_of_columns():
    """Uniform activity across D neurons yields entropy log2(D) and no
    dead neurons."""
    counts = jnp.ones((4, 4))
    stats, entropy, dead_neurons = measure_workload_entropy(counts)
    min_act, max_act, mean_act = stats
    assert float(min_act) == pytest.approx(4.0)
    assert float(max_act) == pytest.approx(4.0)
    assert float(mean_act) == pytest.approx(4.0)
    assert jnp.allclose(entropy, 2.0, atol=1e-6)  # log2(4) = 2
    assert int(dead_neurons) == 0


def test_workload_entropy_detects_dead_column():
    """An all-zero column is reported as a dead neuron and excluded from
    the entropy calculation (entropy of the remaining uniform mass)."""
    counts = jnp.ones((4, 4)).at[:, 2].set(0.0)  # column 2 never spikes
    stats, entropy, dead_neurons = measure_workload_entropy(counts)
    min_act, max_act, mean_act = stats
    assert float(min_act) == pytest.approx(0.0)
    assert float(max_act) == pytest.approx(4.0)
    assert float(mean_act) == pytest.approx(3.0)
    assert int(dead_neurons) == 1
    ## 3 equally active neurons -> entropy = log2(3)
    assert jnp.allclose(entropy, jnp.log2(3.0), atol=1e-6)


def test_workload_entropy_of_all_zero_matrix_is_zero():
    """A fully silent matrix exercises the zero-total-spike guard: the
    entropy must be 0 (not NaN) and every column is dead."""
    counts = jnp.zeros((4, 4))
    stats, entropy, dead_neurons = measure_workload_entropy(counts)
    min_act, max_act, mean_act = stats
    assert float(min_act) == pytest.approx(0.0)
    assert float(max_act) == pytest.approx(0.0)
    assert float(mean_act) == pytest.approx(0.0)
    assert jnp.allclose(entropy, 0.0, atol=1e-6)
    assert int(dead_neurons) == 4


## ---------------------------------------------------------------------
## measure_breadthOfTuningCurve
## ---------------------------------------------------------------------

def test_btc_of_constant_responses_is_one():
    """A neuron responding identically to every stimulus has zero variance
    across the stimulus axis, so its BTC is exactly 1."""
    responses = jnp.ones((2, 3, 2))
    btc = measure_breadthOfTuningCurve(responses)
    assert jnp.allclose(btc, 1.0)


def test_btc_masks_silent_neurons_to_zero():
    """A neuron that never responds (mu == 0) must get BTC = 0, not 1,
    even though its (safe) coefficient of variation is zero."""
    responses = jnp.ones((1, 4, 2)).at[:, :, 1].set(0.0)
    btc = measure_breadthOfTuningCurve(responses, preserve_batch=True)
    assert btc.shape == (2,)
    assert jnp.allclose(btc, jnp.array([1.0, 0.0]))
    ## population average mixes the two neurons: (1.0 + 0.0) / 2
    btc_avg = measure_breadthOfTuningCurve(responses)
    assert jnp.allclose(btc_avg, 0.5)


def test_btc_closed_form_for_linearly_varying_responses():
    """For responses [1, 2, 3]: mu = 2, var = 2/3, C = 1/3, and
    BTC = 1 / (1 + C^2) = 1 / (1 + 1/9) = 0.9."""
    responses = jnp.array([[[1.0], [2.0], [3.0]]])  # (B=1, T=3, D=1)
    btc = measure_breadthOfTuningCurve(responses, preserve_batch=True)
    assert jnp.allclose(btc, jnp.array([0.9]), atol=1e-6)
    assert jnp.allclose(measure_breadthOfTuningCurve(responses), 0.9, atol=1e-6)


## ---------------------------------------------------------------------
## measure_gaussian_KLD
## ---------------------------------------------------------------------

@pytest.mark.parametrize("use_chol_prec", [True, False])
def test_gaussian_kld_shifted_unit_normals(use_chol_prec):
    """KL(N(0, 1) || N(1, 1)) = 0.5 * (1 - 0)^2 = 0.5."""
    mu1 = jnp.array([[0.0]])
    sigma1 = jnp.array([[1.0]])
    mu2 = jnp.array([[1.0]])
    sigma2 = jnp.array([[1.0]])
    kld = measure_gaussian_KLD(mu1, sigma1, mu2, sigma2, use_chol_prec=use_chol_prec)
    assert jnp.allclose(kld, 0.5, atol=1e-6)


@pytest.mark.parametrize("use_chol_prec", [True, False])
def test_gaussian_kld_2d_correlated_closed_form(use_chol_prec):
    """Checks KL(N(mu1, Sigma1) || N(mu2, Sigma2)) against closed-form value."""
    mu1 = jnp.array([[1.0, -0.5]])
    sigma1 = jnp.array([[2.0, 0.5], [0.5, 1.0]])
    mu2 = jnp.array([[0.0, 1.5]])
    sigma2 = jnp.array([[1.5, -0.3], [-0.3, 2.5]])
    kld = measure_gaussian_KLD(mu1, sigma1, mu2, sigma2, use_chol_prec=use_chol_prec)

    diff = (mu2 - mu1)[0]
    sigma2_inv = jnp.linalg.inv(sigma2)
    expected = 0.5 * (
        jnp.log(jnp.linalg.det(sigma2) / jnp.linalg.det(sigma1))
        - 2.0
        + jnp.trace(sigma2_inv @ sigma1)
        + diff @ sigma2_inv @ diff
    )
    assert jnp.allclose(kld, expected, atol=1e-5)


## ---------------------------------------------------------------------
## measure_ACC
## ---------------------------------------------------------------------

def test_acc_with_one_hot_targets():
    """Two of the three arg-max predictions match the one-hot targets."""
    mu = jnp.array([[0.1, 0.9], [0.8, 0.2], [0.3, 0.7]])
    y = jnp.array([[0.0, 1.0], [1.0, 0.0], [1.0, 0.0]])
    assert jnp.allclose(measure_ACC(mu, y), 2.0 / 3.0)


def test_acc_with_class_index_targets():
    """Class-index targets give the same accuracy as their one-hot form."""
    mu = jnp.array([[0.1, 0.9], [0.8, 0.2], [0.3, 0.7]])
    labels = jnp.array([1, 0, 0])
    acc = measure_ACC(mu, labels, extract_label_indx=False)
    assert jnp.allclose(acc, 2.0 / 3.0)
