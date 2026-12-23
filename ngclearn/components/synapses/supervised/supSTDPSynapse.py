import jax.numpy as jnp
from ngclearn import compilable, Compartment
from ngclearn.components.synapses import DenseSynapse


class SupSTDPSynapse(DenseSynapse):
    """
    A dense synaptic cable implementing supervised spike-diming-dependent plasticity (S-STDP / reward-modulated STDP variant).
    Modulates standard pair-based STDP (`a_plus`, `a_minus`) by a per-neuron supervisory signal (`target`): target
    class neurons undergo standard Hebbian STDP (+1), whereas non-target neurons undergo anti-Hebbian STDP (-1)
    to suppress false-positive firing. This includes optional periodic teacher bootstrapping (`teacher_period`) to prevent
    silent-neuron deadlock and column-wise weight normalization (i.e., `weight_norm`).

    | References:
    | Mozafari, M., Kheradpisheh, S.R., Masquelier, T., Nowzari-Dalini, A. and Ganjtabesh, M., 2018. First-spike-based
    | visual categorization using reward-modulated STDP. IEEE transactions on neural networks and learning
    | systems, 29(12), pp.6178-6190.
    |
    | Legenstein, R., Pecevski, D. and Maass, W., 2008. A learning theory for reward-modulated spike-timing-dependent
    | plasticity with application to biofeedback. PLoS computational biology, 4(10), p.e1000180.

    | --- Synapse Compartments: ---
    | inputs - pre-synaptic input spike tensor (batch_size, pre_dim)
    | outputs - post-synaptic projected current tensor (batch_size, post_dim)
    | pre_spike - pre-synaptic binary spike tensor (batch_size, pre_dim)
    | pre_trace - pre-synaptic exponential spike trace (batch_size, pre_dim)
    | post_spike - post-synaptic binary spike tensor (batch_size, post_dim)
    | post_trace - post-synaptic exponential spike trace (batch_size, post_dim)
    | target - supervisory class indicator vector in {0, 1} (batch_size, post_dim)
    | weights - learnable synaptic efficacy matrix (pre_dim, post_dim)
    | dWeights - computed synaptic weight update matrix (pre_dim, post_dim)

    Args:
        name: the string name of this synaptic cable

        shape: tuple specifying the matrix dimensions `(pre_dim, post_dim)` of the
            synaptic weight matrix

        eta: step-size / learning rate for supervised STDP updates (default: 5e-3;
            typical range: `[1e-3, 1e-2]`)

        a_plus: causal LTP amplitude scaling pre-before-post spike coincidences
            (default: 1.0; typical range: `[0.5, 2.0]`)

        a_minus: anti-causal LTD amplitude scaling post-before-pre spike
            coincidences (default: 0.5; typical range: `[0.25, 1.5]`; set slightly
            above `a_plus` when using unnormalized TTFS encodings)

        teacher_period: period (in simulation steps) at which silent target
            neurons receive a teacher spike during training to prevent dead-neuron
            lockout; set to `0.0` to disable teacher bootstrapping, such as when
            using TTFS first-spike winner-take-all competition (default: 10.0)

        weight_norm: column-wise weight normalization applied after each update;
            supported values are `"l2"`, `"l1"`, or `None` (default: `"l2"`; use
            `"l2"` for rate/Poisson encodings of varying spatial density and `None`
            for single-spike TTFS encodings)

        norm_scale: target column norm scale when `weight_norm` is `"l2"` or `"l1"`
            (default: 1.0)

        weight_init: an `ngclearn` `DistributionGenerator` object for initializing
            synaptic weights (default: None)

        bias_init: an `ngclearn` `DistributionGenerator` object for initializing
            synaptic biases, or `None` for unbiased projections (default: None)

        p_conn: synaptic connection probability in `(0.0, 1.0]` used to construct
            the structural connectivity mask (default: 1.0)

        g_conduct_factor: multiplicative post-synaptic conductance scaling factor
            applied to projected outputs (default: 1.0; typical range: `[5.0, 20.0]`
            when `weight_norm="l2"`)

        w_bound: upper hard-clipping and soft-bounding ceiling for synaptic
            weights; set to `<= 0.0` to disable bounding (default: 1.0)

        w_eps: lower non-negative clipping floor `[w_eps, w_bound - w_eps]` when
            `w_bound > 0.0` (default: 0.0)

        batch_size: mini-batch size dimension of incoming pre-synaptic activity (default: 1)

    """

    def __init__( ## supervised-STDP synpatic cable
            self,
            name,
            shape,
            eta=5e-3,
            a_plus=1.0,
            a_minus=0.5,
            w_bound=1.0,
            w_eps=0.0,
            weight_norm="l2",
            norm_scale=1.0,
            teacher_period=10.0, ## set to 0 to disable teacher bootstrapping (when using TTFS first-spike inputs)
            batch_size=1,
            **kwargs
    ):
        super().__init__(name, shape=shape, batch_size=batch_size, **kwargs)
        self.eta, self.a_plus, self.a_minus = eta, a_plus, a_minus
        self.w_bound, self.w_eps = w_bound, w_eps
        self.weight_norm = weight_norm
        self.norm_scale = norm_scale
        self.teacher_period = teacher_period

        self.pre_spike = Compartment(jnp.zeros((batch_size, shape[0])))
        self.pre_trace = Compartment(jnp.zeros((batch_size, shape[0])))
        self.post_spike = Compartment(jnp.zeros((batch_size, shape[1])))
        self.post_trace = Compartment(jnp.zeros((batch_size, shape[1])))
        self.target = Compartment(jnp.zeros((batch_size, shape[1])))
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
        W = self.weights.get()
        s_in, x_tr = self.pre_spike.get(), self.pre_trace.get()
        s_out, y_tr = self.post_spike.get(), self.post_trace.get()
        y_tgt = self.target.get()

        #is_teacher_tick = (jnp.mod(jnp.round(t / dt), 10.0) == 0.0)
        #s_out_teach = jnp.where(is_teacher_tick, jnp.maximum(s_out, y_tgt), s_out)

        is_teacher = (self.teacher_period > 0.0) & (jnp.mod(jnp.round(t / dt), max(self.teacher_period, 1.0)) == 0.0)
        s_out_eff = jnp.where(is_teacher, jnp.maximum(s_out, y_tgt), s_out)
        mod = jnp.where(y_tgt > 0.5, 1.0, -1.0)
        dW = (
            self.a_plus * jnp.matmul(x_tr.T, s_out_eff * mod) -
            self.a_minus * jnp.matmul(s_in.T, y_tr * mod)
        ) / self.batch_size # * 1/B => yields expectation (batch-wise)
        dW = dW * (self.w_bound - W) if self.w_bound > 0.0 else dW
        W_next = jnp.clip(W + self.eta * dW, self.w_eps, self.w_bound - self.w_eps) if self.w_bound > 0.0 else W + self.eta * dW
        ## apply weight constraints/normalization 
        W_next = SupSTDPSynapse._apply_weight_norm(W_next, self.weight_norm, self.norm_scale)

        self.weights.set(W_next)
        self.dWeights.set(dW)

    @compilable
    def reset(self, **kwargs):
        self.pre_spike.set(jnp.zeros((self.batch_size, self.shape[0])))
        self.pre_trace.set(jnp.zeros((self.batch_size, self.shape[0])))
        self.post_spike.set(jnp.zeros((self.batch_size, self.shape[1])))
        self.post_trace.set(jnp.zeros((self.batch_size, self.shape[1])))
        self.dWeights.set(jnp.zeros(self.shape))

