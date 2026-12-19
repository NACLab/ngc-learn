import jax.numpy as jnp
from jax import random

from ngclearn import compilable
from ngclearn import Compartment
from ngclearn.components.synapses import DenseSynapse

class SPSASynapse(DenseSynapse):
    """
    Single/dual-point simultaneous perturbation stochastic approximation (SPSA) synapse (Spall, 1997) with
    self-contained episodic scheduling, running advantage normalization, gradient momentum, learning-rate annealing, L2
    weight decay, and lateral filter decorrelation.

    | References:
    | Spall, J.C., 1997. A one-measurement form of simultaneous perturbation stochastic approximation.
    | Automatica, 33(1), pp.109-112.

    Args:
        name: the string name of this synaptic cable

        shape: tuple specifying the matrix dimensions `(pre_dim, post_dim)` of the
            synaptic weight matrix

        eta: base step-size / learning rate for weight updates (default: 5e-5;
            typical range: `[1e-5, 1e-3]`, scaled inversely with `1 / sigma`)

        eta_decay: hyperbolic inverse-time learning-rate annealing rate
            `eta / (1 + eta_decay * step)` (default: 5e-4; set to `0.0` for a
            constant learning rate; typical range: `[0.0, 1e-3]`)

        sigma: perturbation amplitude applied via Rademacher draws `W + sigma * z`
            (default: 0.02; typical range: `[0.01, 0.08]`; set to `0.0` during
            deterministic evaluation)

        beta_baseline: exponential moving average (EMA) decay factor for tracking
            the scalar loss baseline and advantage variance (default: 0.97;
            typical range: `[0.9, 0.99]`)

        beta_mom: momentum decay factor applied to SPSA gradient estimates across
            episodes (default: 0.9; set to `0.0` for classical memoryless SPSA;
            typical range: `[0.0, 0.95]`)

        w_decay: L2 weight decay coefficient applied prior to clipping and
            normalization (default: 1e-3; set to `0.0` to disable; typical range:
            `[0.0, 5e-3]`)

        lambda_decorr: lateral column-decorrelation penalty weight to discourage
            duplicate receptive fields (default: 0.005; set to `0.0` for supervised
            readouts or when lateral inhibition handles competition; typical range:
            `[0.0, 0.05]`)

        t_perturb: simulation timestamp (in ms) at which a new Rademacher weight
            perturbation is sampled and applied (default: 0.0)

        t_evolve: simulation timestamp (in ms) at which perturbation noise is
            stripped and weights are updated (default: 199.0; typically `T - dt`)

        two_point: if True, alternates `+sigma * z` and `-sigma * z` across
            consecutive episodes to compute a symmetric two-measurement gradient
            estimate; if False, uses single-point SPSA with EMA baseline subtraction
            (default: False)

        weight_norm: optional column-wise weight normalization applied post-update;
            supported values are `"l2"`, `"l1"`, or `None` (default: None; use
            `None` when matching exact target firing rates in MSE readouts)

        norm_scale: target column norm scale when `weight_norm` is `"l2"` or `"l1"`
            (default: 1.0)

        weight_init: an `ngclearn` `DistributionGenerator` object for initializing
            synaptic weights (default: None)

        bias_init: an `ngclearn` `DistributionGenerator` object for initializing
            synaptic biases, or `None` for unbiased projections (default: None)

        p_conn: synaptic connection probability in `(0.0, 1.0]` used to construct
            the structural connectivity mask (default: 1.0)

        g_conduct_factor: multiplicative post-synaptic conductance scaling factor
            applied to projected outputs (default: 1.0)

        sign_value: gradient direction multiplier (`-1.0` to minimize a positive
            loss `L`, `+1.0` to maximize a reward or negative log-likelihood `L`;
            default: -1.0)

        w_bound: upper hard-clipping ceiling for synaptic weights; set to `<= 0.0`
            to disable box clipping (default: 1.0)

        w_eps: lower non-negative clipping floor `[w_eps, w_bound - w_eps]` when
            `w_bound > 0.0` (default: 0.0)

        batch_size: mini-batch size dimension of incoming pre-synaptic activity;
            larger batches (`>= 32–128`) substantially reduce baseline variance in
            single-point SPSA (default: 1)

    """

    def __init__(
        self,
        name,
        shape,
        eta=5e-5,
        eta_decay=5e-4,
        sigma=0.02,
        beta_baseline=0.97,
        beta_mom=0.9,
        w_decay=1e-3,
        lambda_decorr=0.005,
        t_perturb=0.0,
        t_evolve=199.0,
        two_point=False,
        weight_norm=None, #"l2",
        norm_scale=1.0,
        weight_init=None,
        bias_init=None,
        p_conn=1.0,
        g_conduct_factor=1.0,
        sign_value=-1.0,
        w_bound=1.0,
        w_eps=0.0,
        batch_size=1,
        **kwargs
    ):
        super().__init__(
            name,
            shape=shape,
            weight_init=weight_init,
            bias_init=bias_init,
            g_conduct_factor=g_conduct_factor,
            p_conn=p_conn,
            batch_size=batch_size,
            **kwargs
        )
        self.eta = eta
        self.eta_decay = eta_decay
        #self.sigma = sigma
        self.beta_baseline = beta_baseline
        self.beta_mom = beta_mom
        self.w_decay = w_decay
        self.lambda_decorr = lambda_decorr
        self.t_perturb = t_perturb
        self.t_evolve = t_evolve
        self.sign_value = sign_value
        self.w_bound = w_bound
        self.w_eps = w_eps
        self.two_point = two_point
        self.weight_norm = weight_norm
        self.norm_scale = norm_scale

        init_mask = getattr(self, "mask", None)
        if init_mask is not None:
            mask_arr = init_mask.get() if hasattr(init_mask, "get") else init_mask
        else:
            mask_arr = (self.weights.get() != 0.0).astype(self.weights.get().dtype)

        self.conn_mask = Compartment(mask_arr)
        self.loss = Compartment(jnp.zeros((1, 1)))
        self.loss_pos = Compartment(jnp.zeros((1, 1)))
        self.baseline_loss = Compartment(jnp.zeros((1, 1)))
        self.var_loss = Compartment(jnp.ones((1, 1)))
        self.has_baseline = Compartment(jnp.zeros((1, 1)))
        self.step = Compartment(jnp.zeros((1, 1)))
        self.perturbation = Compartment(jnp.zeros(shape))
        self.dWeights = Compartment(jnp.zeros(shape))
        self.momentum = Compartment(jnp.zeros(shape))
        self.sigma = Compartment(jnp.zeros((1, 1)) + sigma)

    @compilable
    def advance_state(self, t, dt, **kwargs):
        ## NOTE:
        ## at `t == t_perturb`, samples a Rademacher perturbation z (or flips -z
        ## on second pass if `two_point=True`) and applies W_eval = W + sigma * z; holds it steady across episode window

        sigma = self.sigma.get()
        x = self.inputs.get()
        W = self.weights.get()
        b = self.biases.get() if self.biases is not None else 0.0
        mask = self.conn_mask.get()
        z_curr = self.perturbation.get()
        key = self.key.get()

        is_start = jnp.abs(t - self.t_perturb) < (0.5 * dt)
        key_next, subkey = random.split(key)
        z_new = random.rademacher(subkey, shape=self.shape, dtype=W.dtype) * mask

        ## use -z_curr on odd steps if two_point=True; otherwise sample fresh +z_new
        is_neg = self.two_point & (jnp.mod(self.step.get()[0, 0], 2.0) > 0.5)
        z_dir = jnp.where(is_neg, -z_curr, z_new)
        z = jnp.where(is_start, z_dir, z_curr)
        W_eval = jnp.where(is_start, (W + sigma * z_dir) * mask, W)
        key_out = jnp.where(is_start & (~is_neg), key_next, key)

        out = jnp.matmul(x, W_eval * self.g_conduct_factor) + b ## do projection (across cable)

        self.perturbation.set(z)
        self.weights.set(W_eval)
        self.outputs.set(out)
        self.key.set(key_out)

    @compilable
    def evolve(self, t, dt, **kwargs):
        ## NOTE:
        ## does nothing (no-op) during intermediate ticks; at `t == t_evolve`, strips perturbation
        ## noise and updates weights using either 1-point SPSA (`two_point=False`)
        ## or symmetric 2-point SPSA (`two_point=True`, updating on odd steps)

        sigma = self.sigma.get()
        W_eval = self.weights.get()
        mask = self.conn_mask.get()
        z = self.perturbation.get()
        loss = jnp.mean(self.loss.get()).reshape((1, 1))
        loss_pos = self.loss_pos.get()
        baseline = self.baseline_loss.get()
        var_l = self.var_loss.get()
        has_base = self.has_baseline.get()
        step = self.step.get()
        mom_prev = self.momentum.get()
        dW_prev = self.dWeights.get()

        is_end = jnp.abs(t - self.t_evolve) < (0.5 * dt)
        is_neg = self.two_point & (jnp.mod(step[0, 0], 2.0) > 0.5)
        do_update = is_end & ((~self.two_point) | is_neg)

        ## recover clean base weights (works for both +z and -z since z holds signed z_dir)
        W_clean = W_eval - sigma * z

        ## advantage signal: 1-point EMA baseline vs. 2-point symmetric (L+ - L-) / 2
        eff_baseline = jnp.where(has_base[0, 0] > 0.5, baseline, loss)
        raw_adv_1pt = loss - eff_baseline
        raw_adv_2pt = 0.5 * (loss_pos - loss)
        raw_adv = jnp.where(self.two_point, raw_adv_2pt, raw_adv_1pt)

        var_cand = jnp.where(
            has_base[0, 0] > 0.5,
            self.beta_baseline * var_l + (1.0 - self.beta_baseline) * (raw_adv ** 2),
            jnp.ones_like(var_l),
        )
        norm_adv = raw_adv / (jnp.sqrt(var_cand) + 1e-4)

        ## calc SPSA gradient estimate (note: on is_neg pass, z = -z_orig, so -z recovers +z_orig)
        z_pos_dir = jnp.where(is_neg, -z, z)
        inv_sigma = jnp.where(sigma > 0.0, 1.0 / jnp.maximum(sigma, 1e-8), 0.0)
        dW_raw = ((norm_adv * inv_sigma) * z_pos_dir) * mask
        mom_cand = self.beta_mom * mom_prev + (1.0 - self.beta_mom) * dW_raw

        ## perform anti-duplicate column decorrelation penalty
        W_norm = W_clean / (jnp.linalg.norm(W_clean, axis=0, keepdims=True) + 1e-6)
        gram = jnp.matmul(W_norm.T, W_norm)
        gram_offdiag = gram - jnp.diag(jnp.diag(gram))
        decorr_grad = jnp.matmul(W_norm, gram_offdiag)

        ## anneal learning rate/step-size
        eff_eta = self.eta / (1.0 + self.eta_decay * step[0, 0])
        W_cand = (
                W_clean
                + self.sign_value * eff_eta * mom_cand
                - eff_eta * self.lambda_decorr * decorr_grad
                - eff_eta * self.w_decay * W_clean
        )
        if self.w_bound > 0.0:
            W_cand = jnp.clip(W_cand, self.w_eps, self.w_bound - self.w_eps)
        W_cand = W_cand * mask


        if self.weight_norm == "l2": ## conduct column-wise weight normalization ("l2", "l1", or None)
            W_cand = self.norm_scale * (W_cand / (jnp.linalg.norm(W_cand, axis=0, keepdims=True) + 1e-8))
        elif self.weight_norm == "l1":
            W_cand = self.norm_scale * (W_cand / (jnp.sum(jnp.abs(W_cand), axis=0, keepdims=True) + 1e-8))
        ## None -> no normalization performed

        ## on pass 1 of 2-point SPSA, restore W_clean (without applying gradient step yet)
        W_next = jnp.where(do_update, W_cand, jnp.where(is_end, W_clean, W_eval))

        baseline_cand = jnp.where(
            has_base[0, 0] > 0.5,
            self.beta_baseline * baseline + (1.0 - self.beta_baseline) * loss,
            loss,
        )

        self.weights.set(W_next)
        self.dWeights.set(jnp.where(do_update, dW_raw, dW_prev))
        self.momentum.set(jnp.where(do_update, mom_cand, mom_prev))
        self.loss_pos.set(jnp.where(is_end & self.two_point & (~is_neg), loss, loss_pos))
        self.baseline_loss.set(jnp.where(do_update, baseline_cand, baseline))
        self.var_loss.set(jnp.where(do_update, var_cand, var_l))
        self.has_baseline.set(jnp.where(do_update, jnp.ones_like(has_base), has_base))
        self.step.set(jnp.where(is_end, step + 1.0, step))
        self.perturbation.set(jnp.where(do_update, jnp.zeros(self.shape), z))

    @compilable
    def reset(self, **kwargs):
        pass ## is a no-op: episodic state is self-managed via t_perturb + t_evolve

