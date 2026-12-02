import math

from jax import numpy as jnp, random
import numpy as np
np.random.seed(42)

from ngclearn import Context, MethodProcess
from ngclearn.components.neurons.spiking.LIFSRM import LIFSRM
from numpy.testing import assert_allclose, assert_array_equal


def _build_lifsrm(ctx_name, tau_m, thr, v_rest, v_reset, subkey):
    """
    Builds an LIFSRM (of one neuronal unit) inside of an ngclearn Context and
    wires up MethodProcess-wrapped advance_state/reset routines (mirroring the
    harness pattern used in test_LIFCell.py).
    """
    with Context(ctx_name) as ctx:
        a = LIFSRM(
            name="a", n_units=1, tau_m=tau_m, thr=thr,
            v_rest=v_rest, v_reset=v_reset, key=subkey
        )
        advance_process = (MethodProcess("advance_proc")
                           >> a.advance_state)
        reset_process = (MethodProcess("reset_proc")
                         >> a.reset)
    return a, advance_process, reset_process


def test_LIFSRM_subthreshold_voltage_decay():
    name = "lifsrm_sub_ctx"
    ## create seeding keys
    dkey = random.PRNGKey(1234)
    dkey, *subkeys = random.split(dkey, 6)
    dt = 1.  # ms
    tau_m = 10.
    v_rest = -65.
    v_reset = -75.
    ## threshold set far above any reachable voltage -> strictly sub-threshold
    a, advance_process, reset_process = _build_lifsrm(
        name, tau_m, thr=0., v_rest=v_rest, v_reset=v_reset, subkey=subkeys[0]
    )

    def clamp(x):
        a.current_j.set(x)

    ## deterministic current sequence
    j_seq = [10., 0., 5., 0., 0., 20., 20., 0.]

    reset_process.run()
    decay = math.exp(-dt / tau_m)
    v_prev = v_rest
    for ts, j_t in enumerate(j_seq):
        clamp(jnp.array([[j_t]]))
        advance_process.run(t=ts * dt, dt=dt)
        ## no spike has occurred, so v = v_rest + j_lowpass at all times, and
        ## the sub-threshold LIF-SRM dynamics follow the analytic recursion:
        ## v_t = v_rest + (v_{t-1} - v_rest) * exp(-dt/tau_m) + (dt/tau_m) * j_t
        expected_v = v_rest + (v_prev - v_rest) * decay + (dt / tau_m) * j_t
        expected_j_lowpass = expected_v - v_rest
        assert_allclose(np.asarray(a.v.get()), np.array([[expected_v]]), rtol=1e-4)
        assert_allclose(np.asarray(a.j_lowpass.get()),
                        np.array([[expected_j_lowpass]]), rtol=1e-4)
        assert_array_equal(np.asarray(a.s.get()), np.array([[0.]]))
        v_prev = expected_v


def test_LIFSRM_spike_emission_and_eta_reset_kernel():
    name = "lifsrm_spike_ctx"
    ## create seeding keys
    dkey = random.PRNGKey(1234)
    dkey, *subkeys = random.split(dkey, 6)
    dt = 1.  # ms
    tau_m = 10.
    thr = -52.
    v_rest = -65.
    v_reset = -75.  ## hyperpolarizing reset (v_reset < v_rest)
    a, advance_process, reset_process = _build_lifsrm(
        name, tau_m, thr=thr, v_rest=v_rest, v_reset=v_reset, subkey=subkeys[0]
    )

    def clamp(x):
        a.current_j.set(x)

    ## a sustained 20 mA pulse yields a low-passed current trace
    ## j_lowpass_t = 2 * (1 - exp(-(t+1)/tau_m)) / (1 - exp(-dt/tau_m)), which
    ## crosses (thr - v_rest) = 13 mV for the first time at t = 9 ms
    ## (j_lowpass_8 ~ 12.47 mV < 13 mV < j_lowpass_9 ~ 13.28 mV)
    n_pulse = 10
    n_cool = 5
    spike_t = 9.0

    reset_process.run()
    decay = math.exp(-dt / tau_m)
    j_lp = 0.0
    spiked = False
    s_out = []
    for ts in range(n_pulse + n_cool):
        j_t = 20. if ts < n_pulse else 0.
        clamp(jnp.array([[j_t]]))
        advance_process.run(t=ts * dt, dt=dt)
        s_out.append(np.asarray(a.s.get()))
        if not spiked:
            j_lp = j_lp * decay + (dt / tau_m) * j_t
            v_pre = v_rest + j_lp  ## pre-reset voltage of this step
            if v_pre > thr:
                spiked = True
                ## spike emitted at exactly the hand-derived crossing step
                assert ts == 9
                assert_array_equal(np.asarray(a.s.get()), np.array([[1.]]))
                assert_allclose(np.asarray(a.v.get()),
                                np.array([[v_reset]]), rtol=1e-5)
                assert_allclose(np.asarray(a.t_last_spike.get()),
                                np.array([[spike_t]]), rtol=1e-5)
            else:
                assert_array_equal(np.asarray(a.s.get()), np.array([[0.]]))
                assert_allclose(np.asarray(a.v.get()),
                                np.array([[v_pre]]), rtol=1e-4)
                assert_array_equal(np.asarray(a.t_last_spike.get()),
                                   np.array([[-1.]]))
        else:
            ## zero input after the spike: v follows the eta-kernel form
            ## v = v_rest + j_lowpass + (v_reset - v_rest) * exp(-(t - t_last)/tau_m)
            j_lp = j_lp * decay
            eta = (v_reset - v_rest) * math.exp(-(ts * dt - spike_t) / tau_m)
            expected_v = v_rest + j_lp + eta
            assert_array_equal(np.asarray(a.s.get()), np.array([[0.]]))
            assert_allclose(np.asarray(a.v.get()),
                            np.array([[expected_v]]), rtol=1e-4)
            assert_allclose(np.asarray(a.t_last_spike.get()),
                            np.array([[spike_t]]), rtol=1e-5)
    ## exactly one spike, emitted at the hand-derived threshold-crossing step
    expected_s = np.zeros((1, n_pulse + n_cool))
    expected_s[0, 9] = 1.
    assert_array_equal(np.concatenate(s_out, axis=1), expected_s)


def test_LIFSRM_reset_restores_initial_compartments():
    name = "lifsrm_reset_ctx"
    ## create seeding keys
    dkey = random.PRNGKey(1234)
    dkey, *subkeys = random.split(dkey, 6)
    dt = 1.  # ms
    tau_m = 10.
    thr = -52.
    v_rest = -65.
    v_reset = -60.  ## default (depolarizing) reset
    a, advance_process, reset_process = _build_lifsrm(
        name, tau_m, thr=thr, v_rest=v_rest, v_reset=v_reset, subkey=subkeys[0]
    )

    def clamp(x):
        a.current_j.set(x)

    reset_process.run()
    for ts in range(11):
        clamp(jnp.array([[20.]]))
        advance_process.run(t=ts * dt, dt=dt)
    ## spikes have been emitted by t = 10 ms (the first at t = 9 ms), so the
    ## state compartments are non-trivial prior to the reset below
    assert_allclose(np.asarray(a.t_last_spike.get()),
                    np.array([[10.]]), rtol=1e-5)

    ## reset should restore all documented initial compartment values
    reset_process.run()
    assert_array_equal(np.asarray(a.current_j.get()), np.array([[0.]]))
    assert_array_equal(np.asarray(a.v.get()), np.array([[v_rest]]))
    assert_array_equal(np.asarray(a.s.get()), np.array([[0.]]))
    assert_array_equal(np.asarray(a.t_last_spike.get()), np.array([[-1.]]))
    assert_array_equal(np.asarray(a.next_spike_t.get()), np.array([[-1.]]))
    assert_array_equal(np.asarray(a.j_lowpass.get()), np.array([[0.]]))
    assert_array_equal(np.asarray(a.last_t_eval.get()), np.array([[0.]]))


def test_LIFSRM_predict_next_spike():
    name = "lifsrm_predict_ctx"
    ## create seeding keys
    dkey = random.PRNGKey(1234)
    dkey, *subkeys = random.split(dkey, 6)
    tau_m = 10.
    thr = -52.
    v_rest = -65.
    v_reset = -75.
    with Context(name) as ctx:
        a = LIFSRM(
            name="a", n_units=1, tau_m=tau_m, thr=thr,
            v_rest=v_rest, v_reset=v_reset, key=subkeys[0]
        )
        reset_process = (MethodProcess("reset_proc")
                         >> a.reset)
        predict_process = (MethodProcess("predict_proc")
                           >> a.predict_next_spike)

    reset_process.run()
    thr_distance = thr - v_rest  ## 13 mV

    ## case 1: low-passed drive alone cannot reach threshold -> flagged -1
    a.j_lowpass.set(jnp.array([[5.]]))
    predict_process.run(t_start=0.)
    assert_array_equal(np.asarray(a.next_spike_t.get()), np.array([[-1.]]))

    ## case 2: strong enough drive -> closed-form logarithmic prediction
    ## next_spike_t = t_start + tau_m * log(j_lowpass / (thr - v_rest))
    j_lp = 20.
    t_start = 3.
    a.j_lowpass.set(jnp.array([[j_lp]]))
    predict_process.run(t_start=t_start)
    expected_t = t_start + tau_m * math.log(j_lp / thr_distance)
    assert_allclose(np.asarray(a.next_spike_t.get()),
                    np.array([[expected_t]]), rtol=1e-4)

    ## case 3: prediction incorporates the post-spike eta reset kernel
    t_last = 2.
    j_lp = 25.
    t_start = 5.
    a.t_last_spike.set(jnp.array([[t_last]]))
    a.j_lowpass.set(jnp.array([[j_lp]]))
    predict_process.run(t_start=t_start)
    eta = (v_reset - v_rest) * math.exp(-(t_start - t_last) / tau_m)
    total_drive = j_lp + eta
    expected_t = t_start + tau_m * math.log(total_drive / thr_distance)
    assert_allclose(np.asarray(a.next_spike_t.get()),
                    np.array([[expected_t]]), rtol=1e-4)
