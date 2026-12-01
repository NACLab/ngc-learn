"""
Spike-train statistics for binary spike trains.

This module computes standard quantitative measures used to characterize
simulated spiking activity -- per-neuron firing rate, inter-spike interval
(ISI) statistics, and Fano factor -- directly from the binary spike trains
emitted by ngc-learn's spiking components. Stacking the 0/1-valued
``outputs`` compartments of a component such as ``PoissonCell``,
``BernoulliCell``, ``LatencyCell``, ``TTFSCell``, ``PhasorCell``, or any of
the spiking neurons under ``ngclearn/components/neurons/spiking/`` over
simulation steps yields an array shaped ``(T, n_units)`` (a single trial) or
``(T, batch_size, n_units)`` (multiple trials), which is the expected input
format for every function in this module.

Conventions used throughout this module:

* ``dt`` is the integration time-step of the simulation, in milliseconds
  (the time unit used throughout ngc-learn),
* firing rates are reported in Hertz (spikes per second),
* ISIs are reported in milliseconds,
* any value of ``spikes`` greater than zero is treated as a spike,
* neurons (or trials) with fewer than two spikes have undefined ISI
  statistics, which are reported as ``NaN``,
* a Fano factor is undefined when the mean spike count is zero and is
  reported as ``NaN``.
"""

from jax import numpy as jnp


def _validate_spikes(spikes):
    """
    Checks (and converts) a spike-train argument.

    Args:
        spikes: candidate binary spike train array, which must be shaped
            ``(T, n_units)`` or ``(T, batch_size, n_units)`` and contain
            no negative values

    Returns:
        the spike train as a jax array
    """
    spikes = jnp.asarray(spikes)
    if spikes.ndim not in (2, 3):
        raise ValueError(
            "spikes must be shaped (T, n_units) or (T, batch_size, n_units); "
            "got shape {}".format(spikes.shape)
        )
    if bool(jnp.any(spikes < 0.)):
        raise ValueError("spikes must not contain negative values")
    if spikes.shape[0] < 1:
        raise ValueError("spikes must contain at least one time step")
    return spikes


def _validate_dt(dt):
    """
    Checks (and converts) an integration time-step argument.

    Args:
        dt: candidate integration time-step, in milliseconds

    Returns:
        the time-step as a positive Python float
    """
    dt = float(dt)
    if dt <= 0.:
        raise ValueError(
            "dt must be a positive number of milliseconds; got {}".format(dt)
        )
    return dt


def _bin_counts(binary, steps):
    """
    Sums a binary train over non-overlapping windows of ``steps`` time steps.

    Args:
        binary: binary spike train shaped (T, n_units) or
            (T, batch_size, n_units); trailing time steps that do not fill
            a complete window are discarded

        steps: number of time steps per window (must be >= 1 and <= T)

    Returns:
        spike counts per window, shaped (n_windows, n_units) or
        (n_windows, batch_size, n_units)
    """
    T = binary.shape[0]
    n_bins = T // steps
    trimmed = binary[:n_bins * steps]
    if binary.ndim == 2:
        return trimmed.reshape(n_bins, steps, binary.shape[1]).sum(axis=1)
    B, N = binary.shape[1], binary.shape[2]
    return trimmed.reshape(n_bins, steps, B, N).sum(axis=1)


def _boxcar_smooth(rates, window):
    """
    Applies a boxcar (moving-average) filter along the first (time-bin) axis
    of a time-binned rate curve. Bins near the edges of the curve are
    averaged over only the bins that the window actually overlaps.

    Args:
        rates: rate curve shaped (n_bins, n_units) or
            (n_bins, batch_size, n_units)

        window: width of the boxcar kernel, in bins (an odd value is
            recommended; values <= 1 return the curve unchanged)

    Returns:
        the smoothed rate curve, with the same shape as ``rates``
    """
    n = rates.shape[0]
    if window <= 1 or n < 2:
        return rates
    half = window // 2
    csum = jnp.concatenate(
        [jnp.zeros((1,) + rates.shape[1:], dtype=rates.dtype),
         jnp.cumsum(rates, axis=0)],
        axis=0,
    )
    pos = jnp.arange(n)
    lo = jnp.clip(pos - half, 0, n)
    hi = jnp.clip(pos + half + 1, 0, n)
    sums = csum[hi] - csum[lo]
    counts = (hi - lo).astype(rates.dtype)
    counts = counts.reshape((n,) + (1,) * (rates.ndim - 1))
    return sums / counts


def firing_rate(spikes, dt, bin_width_ms=None, smooth_window=0):
    """
    Computes per-neuron firing rate(s), in Hertz, from a binary spike train.

    Args:
        spikes: binary spike train shaped (T, n_units) or
            (T, batch_size, n_units) -- e.g., the ``outputs`` compartments
            of a spiking component stacked over T simulation steps; any
            value > 0 is treated as a spike

        dt: integration time-step of the simulation, in milliseconds
            (must be > 0)

        bin_width_ms: optional width of the time bins (in milliseconds) used
            to produce a time-binned firing-rate curve; must be >= dt. If
            None (Default), a single overall firing rate is returned for
            each neuron (and batch element). Trailing time steps that do
            not fill a complete bin are discarded.

        smooth_window: width of an optional boxcar (moving-average) smoothing
            kernel, in bins, applied to the time-binned rate curve
            (Default: 0, i.e., no smoothing); only has an effect when
            ``bin_width_ms`` is provided

    Returns:
        overall rates (``bin_width_ms`` is None): array shaped (n_units) or
        (batch_size, n_units), in Hz, i.e., total spike count divided by
        the total simulated duration T * dt (converted to seconds);

        time-binned rates (``bin_width_ms`` provided): array shaped
        (n_bins, n_units) or (n_bins, batch_size, n_units), in Hz, where
        each bin's spike count is divided by the bin duration

    Raises:
        ValueError: if ``spikes`` has an unsupported dimensionality or
        negative values, if ``dt`` is not positive, or if the (bin) width
        is smaller than one time step or exceeds the train's duration
    """
    spikes = _validate_spikes(spikes)
    dt = _validate_dt(dt)
    binary = (spikes > 0.).astype(jnp.float32)
    T = binary.shape[0]
    if bin_width_ms is None:
        counts = binary.sum(axis=0)
        return counts / ((T * dt) / 1000.)
    bin_width_ms = float(bin_width_ms)
    if bin_width_ms < dt:
        raise ValueError(
            "bin_width_ms ({}) must be at least one time step dt ({})".format(
                bin_width_ms, dt)
        )
    steps = int(round(bin_width_ms / dt))
    if steps < 1:
        raise ValueError("bin_width_ms must correspond to at least one time step")
    if T // steps < 1:
        raise ValueError(
            "bin_width_ms ({}) exceeds the total simulated duration "
            "(T * dt = {} ms)".format(bin_width_ms, T * dt)
        )
    counts = _bin_counts(binary, steps)
    rates = counts / (bin_width_ms / 1000.)
    if smooth_window is not None and int(smooth_window) > 1:
        rates = _boxcar_smooth(rates, int(smooth_window))
    return rates


def isi_statistics(spikes, dt):
    """
    Computes per-neuron inter-spike interval (ISI) statistics from a binary
    spike train.

    Args:
        spikes: binary spike train shaped (T, n_units) or
            (T, batch_size, n_units) -- e.g., the ``outputs`` compartments
            of a spiking component stacked over T simulation steps; any
            value > 0 is treated as a spike

        dt: integration time-step of the simulation, in milliseconds
            (must be > 0)

    Returns:
        a tuple (isi_mean, isi_cv) of arrays shaped (n_units) or
        (batch_size, n_units), where isi_mean is the mean ISI in
        milliseconds and isi_cv is the ISI coefficient of variation
        (standard deviation divided by the mean, using the population
        standard deviation). Neurons (or trials) with fewer than two
        spikes have undefined ISI statistics and both entries are reported
        as NaN for them.

    Raises:
        ValueError: if ``spikes`` has an unsupported dimensionality or
        negative values, or if ``dt`` is not positive
    """
    spikes = _validate_spikes(spikes)
    dt = _validate_dt(dt)
    trailing = spikes.shape[1:]
    if spikes.shape[0] < 2:
        nan = jnp.full(trailing, jnp.nan)
        return nan, nan
    binary = spikes > 0.
    if binary.ndim == 2:
        binary = binary[:, None, :]
    T, B, N = binary.shape
    flat = binary.reshape(T, B * N)
    ## sort spike-time keys per (batch, unit) column: real spike steps
    ## (which are < T) come first, non-spike steps are keyed to T
    idx = jnp.arange(T)
    keys = jnp.where(flat, idx[:, None], T)
    keys = jnp.sort(keys, axis=0)
    diffs = (keys[1:] - keys[:-1]) * dt
    valid = (keys[:-1] < T) & (keys[1:] < T)
    isis = jnp.where(valid, diffs, jnp.nan)
    isi_mean = jnp.nanmean(isis, axis=0)
    isi_std = jnp.nanstd(isis, axis=0)
    isi_cv = isi_std / isi_mean
    return isi_mean.reshape(trailing), isi_cv.reshape(trailing)


def fano_factor(spikes, dt, window_ms=None):
    """
    Computes the per-neuron Fano factor (spike-count variance divided by
    the spike-count mean) of a binary spike train.

    The train is divided into equal time windows of ``window_ms``
    milliseconds (or one window spanning the entire train if ``window_ms``
    is None); spike counts are then pooled across all windows and batch
    trials, and the Fano factor is the population variance of these
    counts divided by their mean, computed per neuron. A Fano factor near
    1 indicates Poisson-like (asynchronous) spiking whereas a value near
    0 indicates regular/clock-like spiking.

    Args:
        spikes: binary spike train shaped (T, n_units) or
            (T, batch_size, n_units) -- e.g., the ``outputs`` compartments
            of a spiking component stacked over T simulation steps; any
            value > 0 is treated as a spike

        dt: integration time-step of the simulation, in milliseconds
            (must be > 0)

        window_ms: optional length of each counting window, in milliseconds;
            must be >= dt. If None (Default), the entire train is treated
            as a single window (so the variance is taken across batch
            trials). Trailing time steps that do not fill a complete
            window are discarded.

    Returns:
        array shaped (n_units,) containing the per-neuron Fano factor;
        neurons whose mean spike count is zero have an undefined Fano
        factor and are reported as NaN

    Raises:
        ValueError: if ``spikes`` has an unsupported dimensionality or
        negative values, if ``dt`` is not positive, or if the window
        length is smaller than one time step or exceeds the train's
        duration
    """
    spikes = _validate_spikes(spikes)
    dt = _validate_dt(dt)
    binary = (spikes > 0.).astype(jnp.float32)
    T = binary.shape[0]
    if window_ms is None:
        steps = T
    else:
        window_ms = float(window_ms)
        if window_ms < dt:
            raise ValueError(
                "window_ms ({}) must be at least one time step dt ({})".format(
                    window_ms, dt)
            )
        steps = int(round(window_ms / dt))
        if steps < 1:
            raise ValueError(
                "window_ms must correspond to at least one time step")
    if T // steps < 1:
        raise ValueError(
            "window_ms ({}) exceeds the total simulated duration "
            "(T * dt = {} ms)".format(window_ms, T * dt)
        )
    counts = _bin_counts(binary, steps)  ## (W, N) or (W, B, N)
    if counts.ndim == 3:
        mean = counts.mean(axis=(0, 1))
        var = counts.var(axis=(0, 1))
    else:
        mean = counts.mean(axis=0)
        var = counts.var(axis=0)
    return jnp.where(mean > 0., var / mean, jnp.nan)
