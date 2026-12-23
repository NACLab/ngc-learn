import jax.numpy as jnp
from jax import random
from ngclearn import compilable
from ngclearn import Compartment
from ngclearn.components.synapses import DenseSynapse

class NodePerturbationSynapse(DenseSynapse):
    """
    Three-factor node perturbation synapse (Werfel, Xie, & Seung, 2003; Fiete & Seung, 2006) augmented with
    optional Sanger asymmetric Gram-Schmidt deflation (`use_sanger_deflation=True`).

    | References:
    | Werfel, J., Xie, X. and Seung, H., 2003. Learning curves for stochastic gradient descent in linear feedforward
    | networks. Advances in neural information processing systems, 16.
    |
    | Fiete, I.R. and Seung, H.S., 2006. Gradient learning in spiking neural networks by dynamic perturbation of
    | conductances. Physical review letters, 97(4), p.048104.
    |
    | Sanger, T.D., 1989. Optimal unsupervised learning in a single-layer linear feedforward neural network.
    | Neural networks, 2(6), pp.459-473.

    Args:
        name: string name of this synaptic cable

        shape: tuple specifying matrix dimensions `(pre_dim, post_dim)` of this synaptic weight matrix

        eta: base step-size / learning rate for weight updates (default: 1e-3; typical range: `[1e-4, 5e-3]`,
            scaling roughly as `sqrt(batch_size)` when `batch_size > 1`)

        eta_decay: hyperbolic inverse-time learning-rate annealing rate `eta / (1 + eta_decay * step)` (default: 1e-4;
            set to `0.0` for  constant learning rate; typical range: `[0.0, 1e-3]`)

        sigma: standard deviation of Gaussian exploratory noise `sigma * xi` injected into post-synaptic currents
            (default: 0.05; typical range: `[0.02, 0.4]`, scaling proportionally with `g_conduct_factor`; set to
            `0.0` during deterministic evaluation)

        gamma_trace: per-tick exponential decay factor for local eligibility trace `e_ij` across an episode
            window (default: 0.95, matching a `20 ms` membrane/trace time constant at `dt = 1.0 ms`; typical range: `[0.9, 1.0]`)

        beta_baseline: exponential moving average (EMA) decay factor for tracking scalar reward/loss baseline and
            advantage variance (default: 0.97; typical range: `[0.9, 0.99]`)

        beta_mom: momentum decay factor applied to eligibility-modulated gradient estimates across episodes
            (default: 0.9; set to `0.0` for classical memoryless node perturbation; typical range: `[0.0, 0.95]`)

        activity_mod: if True, gates post-synaptic noise perturbations by post-synaptic activity trace (`xi * post`)
            during eligibility trace accumulation to reduce credit-assignment variance in large populations;
            if False, uses classical unweighted node perturbation (default: False)

        lambda_sanger: weight on Sanger's asymmetric `triu(y^T y)` deflation term for L2 norm stabilization
            and hierarchical feature separation; set to `0.0` to disable (default: 0.1; typical range: `[0.0, 1.0]`)

        target_norm: target Euclidean column norm `||w_j||_2` enforced by Sanger deflation when `lambda_sanger > 0.0` (default: 1.0)

        w_decay: L2 weight decay coefficient applied prior to clipping (default: 0.0; typical range: `[0.0, 5e-3]`)

        episodic_noise: if True, samples a single post-synaptic noise vector at `t == t_perturb` and holds it
            constant across an episode window to match LIF membrane integration; if False, samples i.i.d. white noise
            on every tick (default: True)

        t_perturb: simulation timestamp (in ms) at which episodic node noise and eligibility traces are initialized (default: 0.0)

        t_evolve: simulation timestamp (in ms) at which accumulated eligibility traces are modulated by advantage and
            applied to update weights (default: 199.0; typically `T - dt`)

        weight_init: an `ngclearn` `DistributionGenerator` object for initializing synaptic weights (default: None)

        bias_init: an `ngclearn` `DistributionGenerator` object for initializing synaptic biases, or `None` for
            unbiased projections (default: None)

        p_conn: synaptic connection probability in `(0.0, 1.0]` used to construct structural connectivity mask (default: 1.0)

        g_conduct_factor: multiplicative post-synaptic conductance scaling factor applied to projected outputs (default: 1.0)

        sign_value: gradient direction multiplier (`-1.0` to minimize a scalar loss,`+1.0` to maximize a scalar reward
            or negative log-likelihood; default: -1.0)

        w_bound: upper hard-clipping ceiling for synaptic weights; set to `<= 0.0` to disable box clipping (default: 0.0)

        w_eps: lower non-negative clipping floor `[w_eps, w_bound - w_eps]` when `w_bound > 0.0` (default: 0.0)

        batch_size: mini-batch size dimension of incoming pre-synaptic activity (default: 1)

    """

    def __init__(
        self,
        name,
        shape,
        eta=1e-3,
        eta_decay=1e-4,
        sigma=0.05,
        gamma_trace=0.95,
        beta_baseline=0.97,
        beta_mom=0.9,
        activity_mod=False,
        lambda_sanger=0.1, # 0 disables Sanger normalization/deflation
        target_norm=1.0,
        w_decay=0.0,
        episodic_noise=True,
        t_perturb=0.0,
        t_evolve=199.0,
        weight_init=None,
        bias_init=None,
        p_conn=1.0,
        g_conduct_factor=1.0,
        sign_value=-1.0,
        w_bound=0.0,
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
        self.gamma_trace = gamma_trace
        self.beta_baseline = beta_baseline
        self.beta_mom = beta_mom
        self.lambda_sanger = lambda_sanger
        self.target_norm = target_norm
        self.w_decay = w_decay
        self.episodic_noise = episodic_noise
        self.t_perturb = t_perturb
        self.t_evolve = t_evolve
        self.sign_value = sign_value
        self.w_bound = w_bound
        self.w_eps = w_eps
        self.activity_mod = activity_mod

        init_mask = getattr(self, "mask", None)
        if init_mask is not None:
            mask_arr = init_mask.get() if hasattr(init_mask, "get") else init_mask
        else:
            mask_arr = (self.weights.get() != 0.0).astype(self.weights.get().dtype)

        self.conn_mask = Compartment(mask_arr)
        self.post = Compartment(jnp.zeros((batch_size, shape[1])))
        self.reward = Compartment(jnp.zeros((1, 1)))
        self.baseline_reward = Compartment(jnp.zeros((1, 1)))
        self.var_reward = Compartment(jnp.ones((1, 1)))
        self.has_baseline = Compartment(jnp.zeros((1, 1)))
        self.step = Compartment(jnp.zeros((1, 1)))
        self.node_noise = Compartment(jnp.zeros((batch_size, shape[1])))
        self.trace = Compartment(jnp.zeros(shape))
        self.dWeights = Compartment(jnp.zeros(shape))
        self.momentum = Compartment(jnp.zeros(shape))
        self.sigma = Compartment(jnp.zeros((1, 1)) + sigma)

    @compilable
    def advance_state(self, t, dt, **kwargs):
        sigma = self.sigma.get()
        x = self.inputs.get()
        W = self.weights.get()
        b = self.biases.get() if self.biases is not None else 0.0
        e = self.trace.get()
        xi_prev = self.node_noise.get()
        mask = self.conn_mask.get()
        key = self.key.get()
        B = x.shape[0]

        is_start = jnp.abs(t - self.t_perturb) < (0.5 * dt)

        key_next, subkey = random.split(key)
        xi_new = random.normal(subkey, shape=(B, self.shape[1]), dtype=W.dtype)
        if self.episodic_noise:
            xi = jnp.where(is_start, xi_new, xi_prev)
            key_out = jnp.where(is_start, key_next, key)
        else:
            xi = xi_new
            key_out = key_next
        out = jnp.matmul(x, W * self.g_conduct_factor) + b + (sigma * xi) ## compute synaptic adjustment

        e_base = jnp.where(is_start, jnp.zeros_like(e), e)
        inv_sigma = jnp.where(sigma > 0.0, 1.0 / jnp.maximum(sigma, 1e-8), 0.0)
        #de = (jnp.matmul(x.T, xi) * (inv_sigma / B)) * mask
        y_curr = self.post.get()  ## post-synaptic variable-trace (B, post_dim)
        xi_eff = jnp.where(self.activity_mod, xi * y_curr, xi)
        de = (jnp.matmul(x.T, xi_eff) * (inv_sigma / B)) * mask
        e_next = self.gamma_trace * e_base + de

        self.outputs.set(out)
        self.node_noise.set(xi)
        self.trace.set(e_next)
        self.key.set(key_out)

    @compilable
    def evolve(self, t, dt, **kwargs):
        sigma = self.sigma.get()
        W = self.weights.get()
        y = self.post.get()
        e = self.trace.get()
        xi = self.node_noise.get()
        mask = self.conn_mask.get()
        reward = jnp.mean(self.reward.get()).reshape((1, 1))
        baseline = self.baseline_reward.get()
        var_rew = self.var_reward.get()
        has_base = self.has_baseline.get()
        step = self.step.get()
        mom_prev = self.momentum.get()
        dW_prev = self.dWeights.get()
        B = y.shape[0]

        is_end = jnp.abs(t - self.t_evolve) < (0.5 * dt)

        ## calculate running mean & variance normalization of scalar feedback
        eff_baseline = jnp.where(has_base[0, 0] > 0.5, baseline, reward)
        raw_adv = reward - eff_baseline
        var_cand = jnp.where(
            has_base[0, 0] > 0.5,
            self.beta_baseline * var_rew + (1.0 - self.beta_baseline) * (raw_adv ** 2),
            jnp.ones_like(var_rew),
        )
        norm_adv = raw_adv / (jnp.sqrt(var_cand) + 1e-4)
        ## node-perturbation gradient estimate + momentum
        dW_raw = (norm_adv * e) * mask
        mom_cand = self.beta_mom * mom_prev + (1.0 - self.beta_mom) * dW_raw

        ## use optional Sanger triu(y^T y) deflation for L2 norm control + orthogonality
        if self.lambda_sanger > 0.:
            post_corr = jnp.matmul(y.T, y) / B
            upper_corr = jnp.triu(post_corr)
            inv_norm_sq = 1.0 / (self.target_norm ** 2 + 1e-8)
            deflation = self.lambda_sanger * inv_norm_sq * jnp.matmul(W, upper_corr)
        else:
            deflation = 0.0

        ## 4. Annealed step-size update
        eff_eta = self.eta / (1.0 + self.eta_decay * step[0, 0])
        W_cand = (
            W
            + self.sign_value * eff_eta * mom_cand
            - eff_eta * deflation
            - eff_eta * self.w_decay * W
        )

        if self.w_bound > 0.0:
            W_cand = jnp.clip(W_cand, self.w_eps, self.w_bound - self.w_eps)
        W_cand = W_cand * mask

        baseline_cand = jnp.where(
            has_base[0, 0] > 0.5,
            self.beta_baseline * baseline + (1.0 - self.beta_baseline) * reward,
            reward,
        )

        ## store compartment value updates
        self.weights.set(jnp.where(is_end, W_cand, W))
        self.dWeights.set(jnp.where(is_end, dW_raw, dW_prev))
        self.momentum.set(jnp.where(is_end, mom_cand, mom_prev))
        self.baseline_reward.set(jnp.where(is_end, baseline_cand, baseline))
        self.var_reward.set(jnp.where(is_end, var_cand, var_rew))
        self.has_baseline.set(jnp.where(is_end, jnp.ones_like(has_base), has_base))
        self.step.set(jnp.where(is_end, step + 1.0, step))
        self.trace.set(jnp.where(is_end, jnp.zeros(self.shape), e))
        self.node_noise.set(jnp.where(is_end, jnp.zeros_like(xi), xi))

    @compilable
    def reset(self, **kwargs):
        pass ## pass-through this reset command (no-op)

