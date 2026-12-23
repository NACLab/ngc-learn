import jax.numpy as jnp
from ngclearn import compilable, Compartment
from ngclearn.components.synapses import DenseSynapse


class ReSuMeSynapse(DenseSynapse):
    """
    A dense synaptic cable implementing remote supervised method (ReSuMe) plasticity. Note this cable
    trains output spiking neurons to match desired target spike trains (`target_spike`, `target_trace`) by combining
    Hebbian/anti-Hebbian spike-timing windows driven by the error spike train `(s_target - s_post)` w/ a non-Hebbian
    bootstrap bias (`a_d`) and multiplicative soft-bounding

    | References:
    | Ponulak, F. and Kasiński, A., 2010. Supervised learning in spiking neural networks with ReSuMe: sequence learning,
    | classification, and spike shifting. Neural computation, 22(2), pp.467-510.
    |
    | PPonulak, F., 2005. ReSuMe - new supervised learning method for spiking neural networks. Institute of Control and
    | Information Engineering, Poznoń University of Technology. Tech. rep, Tech. Rep.

    | --- Synapse Compartments: ---
    | inputs - pre-synaptic input spike tensor (batch_size, pre_dim)
    | outputs - post-synaptic projected current tensor (batch_size, post_dim)
    | pre_spike - pre-synaptic binary spike tensor (batch_size, pre_dim)
    | pre_trace - pre-synaptic exponential spike trace (batch_size, pre_dim)
    | post_spike - actual post-synaptic binary spike tensor (batch_size, post_dim)
    | post_trace - actual post-synaptic exponential trace (batch_size, post_dim)
    | target_spike - desired teacher binary spike tensor (batch_size, post_dim)
    | target_trace - desired teacher exponential trace (batch_size, post_dim)
    | weights - learnable synaptic efficacy matrix (pre_dim, post_dim)
    | dWeights - computed synaptic weight update matrix (pre_dim, post_dim)

    Args:
        name: string name of this synaptic cable

        shape: tuple specifying matrix dimensions `(pre_dim, post_dim)` of the synaptic weight matrix

        eta: step-size / learning rate for ReSuMe weight updates (default: 3e-3; typical range: `[1e-3, 1e-2]`)

        a_d: non-Hebbian constant bias scaling `(s_target - s_post)` to bootstrap silent output neurons when teacher
            spikes arrive (default: 0.005; typical range: `[0.0, 0.05]`; keep small to avoid eroding active
            features if output firing rates temporarily exceed teacher rates)

        weight_norm: column-wise weight normalization applied after each update; supported values are `"l2"`, `"l1"`,
            or `None` (default: `"l2"`; use`"l2"` in multi-class Poisson classification to equalize template energy
            across patterns of varying density)

        norm_scale: target column norm scale when `weight_norm` is `"l2"` or `"l1"` (default: 1.0)

        weight_init: an `ngclearn` `DistributionGenerator` object for initializing synaptic weights (default: None)

        bias_init: an `ngclearn` `DistributionGenerator` object for initializing synaptic biases, or `None` for
            unbiased projections (default: None)

        p_conn: synaptic connection probability in `(0.0, 1.0]` used to construct structural connectivity mask (default: 1.0)

        g_conduct_factor: multiplicative post-synaptic conductance scaling factor applied to projected outputs
            (default: 1.0; typical range: `[5.0, 20.0]` when `weight_norm="l2"`)

        w_bound: upper hard-clipping and multiplicative soft-bounding ceiling for synaptic weights; set to `<= 0.0` to
            disable bounding (default: 1.0)

        w_eps: lower non-negative clipping floor `[w_eps, w_bound - w_eps]` when `w_bound > 0.0` (default: 0.0)

        batch_size: mini-batch size dimension of incoming pre-synaptic activity (default: 1)

    """

    def __init__( ## ReSuMe synpatic cable
        self,
        name,
        shape,
        eta=2e-3,
        a_d=0.05,
        w_bound=1.0,
        w_eps=0.0,
        weight_norm="l2",
        norm_scale=1.0,
        batch_size=1,
        **kwargs
    ):
        super().__init__(name, shape=shape, batch_size=batch_size, **kwargs)
        self.eta, self.a_d, self.w_bound, self.w_eps = eta, a_d, w_bound, w_eps
        self.weight_norm = weight_norm
        self.norm_scale = norm_scale

        self.pre_spike = Compartment(jnp.zeros((batch_size, shape[0])))
        self.pre_trace = Compartment(jnp.zeros((batch_size, shape[0])))
        self.post_spike = Compartment(jnp.zeros((batch_size, shape[1])))
        self.post_trace = Compartment(jnp.zeros((batch_size, shape[1])))
        self.target_spike = Compartment(jnp.zeros((batch_size, shape[1])))
        self.target_trace = Compartment(jnp.zeros((batch_size, shape[1])))
        self.dWeights = Compartment(jnp.zeros(shape))

    @staticmethod
    def _apply_weight_norm(W, weight_norm, norm_scale=1.0, eps=1e-8):
        if weight_norm == "l2":
            return norm_scale * (W / (jnp.linalg.norm(W, axis=0, keepdims=True) + eps))
        elif weight_norm == "l1":
            return norm_scale * (W / (jnp.sum(jnp.abs(W), axis=0, keepdims=True) + eps))
        return W

    @compilable
    def evolve(self, t, dt, **kwargs):
        W, s_in, x_tr = self.weights.get(), self.pre_spike.get(), self.pre_trace.get()
        s_out, y_tr = self.post_spike.get(), self.post_trace.get()
        s_d, yd_tr = self.target_spike.get(), self.target_trace.get()

        # err = s_d - s_out
        # dW_raw = (
        #     jnp.matmul(x_tr.T, err)
        #     + self.a_d * jnp.sum(err, axis=0, keepdims=True)
        #     + jnp.matmul(s_in.T, yd_tr - y_tr)
        # ) / self.batch_size
        # dW = jnp.where(dW_raw > 0.0, dW_raw * (self.w_bound - W), dW_raw * W)
        # W_next = jnp.clip(W + self.eta * dW, self.w_eps, self.w_bound - self.w_eps)
        # W_next = W_next / (jnp.linalg.norm(W_next, axis=0, keepdims=True) + 1e-8)

        err = s_d - s_out
        dW_raw = (
            jnp.matmul(x_tr.T, err) +
            self.a_d * jnp.sum(err, axis=0, keepdims=True
        ) + jnp.matmul(s_in.T, yd_tr - y_tr)) / self.batch_size ## * 1 / B => yields an expectation (batch-wise)
        ## apply soft-bounding to (LTP) updates
        dW = jnp.where(dW_raw > 0.0, dW_raw * (self.w_bound - W), dW_raw * W) if self.w_bound > 0.0 else dW_raw
        W_next = jnp.clip(W + self.eta * dW, self.w_eps, self.w_bound - self.w_eps) if self.w_bound > 0.0 else W + self.eta * dW
        W_next = ReSuMeSynapse._apply_weight_norm(W_next, self.weight_norm, self.norm_scale)

        self.weights.set(W_next)
        self.dWeights.set(dW)

    @compilable
    def reset(self, **kwargs):
        self.pre_spike.set(jnp.zeros((self.batch_size, self.shape[0])))
        self.pre_trace.set(jnp.zeros((self.batch_size, self.shape[0])))
        self.post_spike.set(jnp.zeros((self.batch_size, self.shape[1])))
        self.post_trace.set(jnp.zeros((self.batch_size, self.shape[1])))
        self.target_spike.set(jnp.zeros((self.batch_size, self.shape[1])))
        self.target_trace.set(jnp.zeros((self.batch_size, self.shape[1])))
        self.dWeights.set(jnp.zeros(self.shape))

