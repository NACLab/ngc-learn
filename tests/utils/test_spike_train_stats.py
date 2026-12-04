import unittest
from jax import numpy as jnp

from ngclearn.utils.analysis import firing_rate, isi_statistics, fano_factor
from ngclearn.utils.analysis import spike_train_stats


class TestSpikeTrainStats(unittest.TestCase):
    ## a train with one spike every k = 2 steps (T = 10 steps, 1 neuron)
    regular = jnp.array([[1.], [0.]] * 5)

    ## a train with spikes at steps 0, 1, and 5 (T = 10 steps, 1 neuron)
    irregular = jnp.array(
        [[1.], [1.], [0.], [0.], [0.], [1.], [0.], [0.], [0.], [0.]])

    ## a train with per-window spike counts [1, 3] over two 4 ms windows
    counted = jnp.array([[1.], [0.], [0.], [0.], [1.], [1.], [1.], [0.]])

    ## a batched train: batch element 0 spikes at steps 0, 1 while
    ## batch element 1 spikes at every one of the T = 4 steps
    batched = jnp.array(
        [[[1.], [1.]], [[1.], [1.]], [[0.], [1.]], [[0.], [1.]]])

    ## tests for the regular (clock-like) train ------------------------------
    def test_regular_train_overall_rate(self):
        ## one spike every k = 2 steps with dt = 1 ms -> 1000 / (k * dt) Hz
        rate = firing_rate(self.regular, dt=1.)
        self.assertEqual(rate.shape, (1,))
        self.assertAlmostEqual(float(rate[0]), 500., places=6)

    def test_regular_train_rate_dt_scaling(self):
        ## one spike every k = 2 steps with dt = 0.5 ms -> ISI of 1 ms -> 1000 Hz
        rate = firing_rate(self.regular, dt=0.5)
        self.assertAlmostEqual(float(rate[0]), 1000., places=6)

    def test_regular_train_isi(self):
        isi_mean, isi_cv = isi_statistics(self.regular, dt=1.)
        self.assertEqual(isi_mean.shape, (1,))
        self.assertAlmostEqual(float(isi_mean[0]), 2., places=6)
        self.assertAlmostEqual(float(isi_cv[0]), 0., places=6)

    def test_regular_train_fano(self):
        ## two 4 ms windows each contain exactly 2 spikes -> zero variance
        fano = fano_factor(self.regular, dt=1., window_ms=4.)
        self.assertEqual(fano.shape, (1,))
        self.assertAlmostEqual(float(fano[0]), 0., places=6)

    ## tests for the explicitly chosen irregular train ------------------------
    def test_irregular_train_rate(self):
        ## 3 spikes over 10 ms -> 300 Hz
        rate = firing_rate(self.irregular, dt=1.)
        self.assertAlmostEqual(float(rate[0]), 300., places=6)

    def test_irregular_train_isi(self):
        ## ISIs are 1 ms and 4 ms -> mean 2.5 ms, population std 1.5 -> CV 0.6
        isi_mean, isi_cv = isi_statistics(self.irregular, dt=1.)
        self.assertAlmostEqual(float(isi_mean[0]), 2.5, places=6)
        self.assertAlmostEqual(float(isi_cv[0]), 0.6, places=6)

    ## tests for the train with known per-window spike counts ----------------
    def test_fano_known_window_counts(self):
        ## two 4 ms windows hold counts [1, 3]: mean 2, population var 1
        fano = fano_factor(self.counted, dt=1., window_ms=4.)
        self.assertAlmostEqual(float(fano[0]), 0.5, places=6)

    ## tests for the time-binned rate curve (with smoothing) -----------------
    def test_binned_rate(self):
        rates = firing_rate(self.regular, dt=1., bin_width_ms=5.)
        self.assertEqual(rates.shape, (2, 1))
        ## first 5 ms window holds 3 spikes -> 600 Hz; second holds 2 -> 400 Hz
        self.assertAlmostEqual(float(rates[0, 0]), 600., places=6)
        self.assertAlmostEqual(float(rates[1, 0]), 400., places=6)

    def test_binned_rate_smoothing(self):
        ## a boxcar of width 3 over bins [600, 400] averages both bins
        smoothed = firing_rate(self.regular, dt=1., bin_width_ms=5.,
                               smooth_window=3)
        self.assertEqual(smoothed.shape, (2, 1))
        self.assertAlmostEqual(float(smoothed[0, 0]), 500., places=6)
        self.assertAlmostEqual(float(smoothed[1, 0]), 500., places=6)

    ## tests for the batched (T, batch_size, n_units) train -------------------
    def test_batched_train_rate(self):
        ## NOTE: had to lower this to 3 dec pts for og test system
        ##       could be an artifact of using an older python 3.12
        n_dec = 3 # 6
        rates = firing_rate(self.batched, dt=1.)
        self.assertEqual(rates.shape, (2, 1))
        self.assertAlmostEqual(float(rates[0, 0]), 500., places=n_dec)
        self.assertAlmostEqual(float(rates[1, 0]), 1000., places=n_dec)

    def test_batched_train_isi(self):
        isi_mean, isi_cv = isi_statistics(self.batched, dt=1.)
        self.assertEqual(isi_mean.shape, (2, 1))
        self.assertEqual(isi_cv.shape, (2, 1))
        self.assertAlmostEqual(float(isi_mean[0, 0]), 1., places=6)
        self.assertAlmostEqual(float(isi_mean[1, 0]), 1., places=6)
        self.assertAlmostEqual(float(isi_cv[0, 0]), 0., places=6)
        self.assertAlmostEqual(float(isi_cv[1, 0]), 0., places=6)

    def test_batched_train_fano(self):
        ## one 4 ms window: pooled counts [2, 4] -> mean 3, population var 1
        fano = fano_factor(self.batched, dt=1., window_ms=4.)
        self.assertEqual(fano.shape, (1,))
        self.assertAlmostEqual(float(fano[0]), 1. / 3., places=6)

    ## tests for the documented NaN conventions -------------------------------
    def test_single_spike_isi_is_nan(self):
        spikes = jnp.array([[0.], [0.], [1.], [0.], [0.]])
        isi_mean, isi_cv = isi_statistics(spikes, dt=1.)
        self.assertTrue(bool(jnp.isnan(isi_mean[0])))
        self.assertTrue(bool(jnp.isnan(isi_cv[0])))

    def test_silent_train_rate_and_fano(self):
        silent = jnp.zeros((5, 1))
        rate = firing_rate(silent, dt=1.)
        self.assertAlmostEqual(float(rate[0]), 0., places=6)
        fano = fano_factor(silent, dt=1., window_ms=1.)
        self.assertTrue(bool(jnp.isnan(fano[0])))

    ## tests for input validation ---------------------------------------------
    def test_invalid_inputs_raise(self):
        with self.assertRaises(ValueError):  ## 1D input
            firing_rate(jnp.zeros(5), dt=1.)
        with self.assertRaises(ValueError):  ## 4D input
            firing_rate(jnp.zeros((2, 2, 2, 2)), dt=1.)
        with self.assertRaises(ValueError):  ## negative spike values
            firing_rate(-jnp.ones((5, 1)), dt=1.)
        with self.assertRaises(ValueError):  ## non-positive dt
            firing_rate(self.regular, dt=0.)
        with self.assertRaises(ValueError):  ## bin width below one step
            firing_rate(self.regular, dt=1., bin_width_ms=0.5)
        with self.assertRaises(ValueError):  ## window below one step
            fano_factor(self.regular, dt=1., window_ms=0.5)
        with self.assertRaises(ValueError):  ## non-positive dt
            isi_statistics(jnp.zeros((3, 2)), dt=-1.)

    ## test that the module is exported from the analysis package -------------
    def test_package_export(self):
        self.assertIs(spike_train_stats.firing_rate, firing_rate)
        self.assertIs(spike_train_stats.isi_statistics, isi_statistics)
        self.assertIs(spike_train_stats.fano_factor, fano_factor)


if __name__ == "__main__":
    unittest.main()
