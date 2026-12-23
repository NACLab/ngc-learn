import jax
import pickle
from jax import random, numpy as jnp, jit
from functools import partial
from ngclearn.utils.optim import get_opt_init_fn, get_opt_step_fn

from ngclearn import compilable
from ngclearn import Compartment
from ngclearn.components.synapses import DenseSynapse
from ngclearn.utils import tensorstats
from ngcsimlib import deprecate_args
from ngclearn.utils.io_utils import save_pkl, load_pkl

@partial(jit, static_argnums=[3, 4, 6, 7, 8, 9])
def _calc_update(
    pre, post, W, w_bound, is_nonnegative=True, signVal=1., prior_type=None, prior_lmbda=0.,
    pre_wght=1., post_wght=1.
):
    """
    Compute a tensor of adjustments to be applied to a synaptic value matrix.

    Args:
        pre: pre-synaptic statistic to drive Hebbian update

        post: post-synaptic statistic to drive Hebbian update

        W: synaptic weight values (at time t)

        w_bound: maximum value to enforce over newly computed efficacies

        is_nonnegative: (Unused)

        signVal: multiplicative factor to modulate final update by (good for
            flipping the signs of a computed synaptic change matrix)

        prior_type: prior type or name (Default: None)

        prior_lmbda: prior parameter (Default: 0.0)

        pre_wght: pre-synaptic weighting term (Default: 1.)

        post_wght: post-synaptic weighting term (Default: 1.)

    Returns:
        an update/adjustment matrix, an update adjustment vector (for biases)
    """
    _pre = pre * pre_wght
    _post = post * post_wght
    dW = jnp.matmul(_pre.T, _post) ## calc Hebbian adjustment
    db = jnp.sum(_post, axis=0, keepdims=True) ## calc Hebbian adjustment to bias/base-rates
    dW_reg = 0. ## synaptic decay term

    if w_bound > 0.: ## induce any synaptic value bounding
        dW = dW * (w_bound - jnp.abs(W))
    ## apply synaptic priors
    if prior_type == "l2" or prior_type == "ridge":
        dW_reg = -W * prior_lmbda
    if prior_type == "l1" or prior_type == "lasso":
        dW_reg = -jnp.sign(W) * prior_lmbda
    if prior_type == "l1l2" or prior_type == "elastic_net":
        l1_ratio = prior_lmbda[1]
        prior_scale = prior_lmbda[0]
        dW_reg = -jnp.sign(W) * l1_ratio - W * (1 - l1_ratio) / 2
        dW_reg = dW_reg * prior_scale
    ## produce final update/adjustment
    dW = dW + dW_reg
    return dW * signVal, db * signVal

@partial(jit, static_argnums=[1, 2])
def _enforce_constraints(W, w_bound, is_nonnegative=True):
    """
    Enforces constraints that the (synaptic) efficacies/values within matrix
    `W` must adhere to.

    Args:
        W: synaptic weight values (at time t)

        w_bound: maximum value to enforce over newly computed efficacies

        is_nonnegative: ensure updated value matrix is strictly non-negative

    Returns:
        the newly evolved synaptic weight value matrix
    """
    _W = W
    if w_bound > 0.:
        if is_nonnegative:
            _W = jnp.clip(_W, 0., w_bound)
        else:
            _W = jnp.clip(_W, -w_bound, w_bound)
    return _W


class HebbianSynapse(DenseSynapse):
    """
    A synaptic cable that adjusts its efficacies via a two-factor Hebbian
    adjustment rule.

    | --- Synapse Compartments: ---
    | inputs - input (takes in external signals)
    | outputs - output signals (transformation induced by synapses)
    | weights - current value matrix of synaptic efficacies
    | biases - current value vector of synaptic bias values
    | eta - current (dynamic) learning rate / step-size
    | sign_value - current sign multiplier
    | key - JAX PRNG key
    | --- Synaptic Plasticity Compartments: ---
    | pre - pre-synaptic signal to drive first term of Hebbian update (takes in external signals)
    | post - post-synaptic signal to drive 2nd term of Hebbian update (takes in external signals)
    | dWeights - current delta matrix containing changes to be applied to synaptic efficacies
    | dBiases - current delta vector containing changes to be applied to bias values
    | opt_params - locally-embedded optimizer statisticis (e.g., Adam 1st/2nd moments if adam is used)

    Args:
        name: the string name of this cell

        shape: tuple specifying shape of this synaptic cable (usually a 2-tuple
            with number of inputs by number of outputs)

        eta: global learning rate

        weight_init: a kernel to drive initialization of this synaptic cable's values;
            typically a tuple with 1st element as a string calling the name of
            initialization to use

        bias_init: a kernel to drive initialization of biases for this synaptic cable
            (Default: None, which turns off/disables biases)

        w_bound: maximum weight to softly bound this cable's value matrix to; if
            set to 0, then no synaptic value bounding will be applied

        is_nonnegative: enforce that synaptic efficacies are always non-negative
            after each synaptic update (if False, no constraint will be applied)

        prior: a kernel to drive prior of this synaptic cable's values;
            typically a tuple with 1st element as a string calling the name of
            prior to use and 2nd element as a floating point number
            calling the prior parameter lambda (Default: ('constant', 0.))
            currently it supports "l1"/"lasso"/"laplacian" or "l2"/"ridge"/"gaussian" or "l1l2"/"elastic_net".
            usage guide:
            prior = ('l1', 0.01) or prior = ('lasso', lmbda)
            prior = ('l2', 0.01) or prior = ('ridge', lmbda)
            prior = ('l1l2', (0.01, 0.01)) or prior = ('elastic_net', (lmbda, l1_ratio))

        sign_value: multiplicative factor to apply to final synaptic update before
            it is applied to synapses; this is useful if gradient descent style
            optimization is required (as Hebbian rules typically yield
            adjustments for ascent)

        optim_type: optimization scheme to physically alter synaptic values
            once an update is computed (Default: "sgd"); supported schemes
            include "sgd" and "adam"

            :Note: technically, if "sgd" or "adam" is used but `signVal = 1`,
                then the ascent form of each rule is employed (signVal = -1) or
                a negative learning rate will mean a descent form of the
                `optim_scheme` is being employed

        pre_wght: pre-synaptic weighting factor (Default: 1.)

        post_wght: post-synaptic weighting factor (Default: 1.)

        g_conduct_factor: a fixed scaling factor to apply to synaptic transform
            (Default: 1.), i.e., yields: out = ((W * g_conduct_factor) * in) + b

        p_conn: probability of a connection existing (default: 1.); setting
            this to < 1. will result in a sparser synaptic structure
    """

    @deprecate_args(_rebind=True, w_decay='prior', resist_scale='g_conduct_factor')
    def __init__(
            self,
            name,
            shape,
            eta=0.,
            weight_init=None,
            bias_init=None,
            w_bound=1.,
            is_nonnegative=False,
            prior=("constant", 0.),
            w_decay=0.,
            sign_value=1.,
            optim_type="sgd",
            pre_wght=1.,
            post_wght=1.,
            p_conn=1.,
            g_conduct_factor=1.,
            avg_batch=False,
            batch_size=1,
            **kwargs
    ):
        super().__init__(
            name, shape=shape, weight_init=weight_init, bias_init=bias_init, g_conduct_factor=g_conduct_factor,
            p_conn=p_conn, batch_size=batch_size, **kwargs
        )

        if w_decay > 0.:
            prior = ('l2', w_decay)

        prior_type, prior_lmbda = prior
        if prior_type is None:
            prior_type = "constant"
        ## synaptic plasticity properties and characteristics
        self.shape = shape
        self.Rscale = g_conduct_factor
        self.prior_type = prior_type
        if self.prior_type.lower() == "gaussian":
            self.prior_type = "ridge"
        elif self.prior_type.lower() == "laplacian":
            self.prior_type = "lasso"
        self.prior_lmbda = prior_lmbda
        self.w_bound = w_bound
        self.pre_wght = pre_wght
        self.post_wght = post_wght
        self.is_nonnegative = is_nonnegative
        self.avg_batch = avg_batch

        ## optimization / adjustment properties (unit eta=1.0 allows dynamic self.eta scaling)
        self.init_eta = eta
        self.opt = get_opt_step_fn(optim_type, eta=eta)

        # compartments (state of the cell, parameters, will be updated through stateless calls)
        self.preVals = jnp.zeros((self.batch_size, shape[0]))
        self.postVals = jnp.zeros((self.batch_size, shape[1]))
        self.pre = Compartment(self.preVals)
        self.post = Compartment(self.postVals)
        self.eta = Compartment(eta)
        self.sign_value = Compartment(sign_value)
        self.apply_update = Compartment(1.0)
        self.dWeights = Compartment(jnp.zeros(shape))
        self.dBiases = Compartment(jnp.zeros((1, shape[1])))
        self.dW_acc = Compartment(jnp.zeros(shape))
        self.db_acc = Compartment(jnp.zeros((1, shape[1])))

        # NOTE: we don't save this compartment directly b/c it is a tuple and cannot be saved directly by numpy
        self.opt_params = Compartment(
            get_opt_init_fn(optim_type)([self.weights.get(), self.biases.get()] if bias_init else [self.weights.get()]),
            auto_save=False
        )

    def save(self, directory: str):
        super().save(directory)
        save_pkl(directory, self.name + "_opt_params", self.opt_params.get())

    def load(self, directory: str):
        super().load(directory)
        self.opt_params.set(load_pkl(directory, self.name + "_opt_params"))

    @staticmethod
    def _compute_update(
        w_bound, is_nonnegative, sign_value, prior_type, prior_lmbda, pre_wght, post_wght, pre, post, weights
    ): ## calculate synaptic update values
        dW, db = _calc_update(
            pre, post, weights, w_bound, is_nonnegative=is_nonnegative,
            signVal=sign_value, prior_type=prior_type, prior_lmbda=prior_lmbda, pre_wght=pre_wght,
            post_wght=post_wght)
        return dW, db

    @compilable
    def calc_update(self):
        ## get variables
        pre = self.pre.get()
        post = self.post.get()
        weights = self.weights.get()
        sign_value = self.sign_value.get()

        ## calculate synaptic update values
        dWeights, dBiases = HebbianSynapse._compute_update(
            self.w_bound, self.is_nonnegative, sign_value, self.prior_type, self.prior_lmbda, self.pre_wght,
            self.post_wght, pre, post, weights
        )
        if self.avg_batch:
            batch_scale = 1.0 / pre.shape[0]
            dWeights = dWeights * batch_scale
            dBiases = dBiases * batch_scale

        self.dWeights.set(dWeights)
        self.dBiases.set(dBiases)

    @compilable
    def evolve(self, dt):
        ## get variables
        pre = self.pre.get()
        post = self.post.get()
        weights = self.weights.get()
        biases = self.biases.get()
        opt_params = self.opt_params.get()
        eta = self.eta.get()
        sign_value = self.sign_value.get()
        do_apply = self.apply_update.get() > 0.5

        ## calculate instantaneous synaptic update values for current phase
        dW_inst, db_inst = HebbianSynapse._compute_update(
            self.w_bound, self.is_nonnegative, sign_value, self.prior_type, self.prior_lmbda, self.pre_wght,
            self.post_wght, pre, post, weights
        )
        if self.avg_batch:
            batch_scale = 1.0 / pre.shape[0]
            dW_inst = dW_inst * batch_scale
            db_inst = db_inst * batch_scale

        ## accumulate across phases
        dWeights = self.dW_acc.get() + dW_inst
        dBiases = self.db_acc.get() + db_inst

        ## conduct a step of optimization (scaled by dynamic eta)
        eta_scale = (eta / self.init_eta) if self.init_eta != 0. else 0.

        ## conduct a step of optimization (unscaled input gradients so Adam/SGD behave identically to original)
        if self.bias_init != None:
            next_opt_params, [opt_weights, opt_biases] = self.opt(
                opt_params, [weights, biases], [dWeights, dBiases]
            )
            next_weights = weights + (opt_weights - weights) * eta_scale
            next_biases = biases + (opt_biases - biases) * eta_scale
        else: ## ignore db since no biases configured
            next_opt_params, [opt_weights] = self.opt(
                opt_params, [weights], [dWeights]
            )
            next_weights = weights + (opt_weights - weights) * eta_scale
            next_biases = biases

        ## ensure synaptic efficacies adhere to constraints
        next_weights = _enforce_constraints(next_weights, self.w_bound, is_nonnegative=self.is_nonnegative)
        next_weights = next_weights * self.mask.get()

        ## conditionally commit updates and reset accumulators when apply_update == 1.0
        weights = jnp.where(do_apply, next_weights, weights)
        biases = jnp.where(do_apply, next_biases, biases)
        opt_params = jax.tree_util.tree_map(
            lambda new_p, old_p: jnp.where(do_apply, new_p, old_p), next_opt_params, opt_params
        )
        dW_acc = jnp.where(do_apply, jnp.zeros(self.shape), dWeights)
        db_acc = jnp.where(do_apply, jnp.zeros((1, self.shape[1])), dBiases)

        # Update compartments
        self.opt_params.set(opt_params)
        self.weights.set(weights)
        self.biases.set(biases)
        self.dWeights.set(dWeights)
        self.dBiases.set(dBiases)
        self.dW_acc.set(dW_acc)
        self.db_acc.set(db_acc)

    @compilable
    def reset(self):
        preVals = jnp.zeros((self.batch_size, self.shape[0]))
        postVals = jnp.zeros((self.batch_size, self.shape[1]))
        if not self.inputs.targeted:
            self.inputs.set(preVals)
        self.outputs.set(postVals) # outputs
        self.pre.set(preVals) # pre
        self.post.set(postVals) # post
        self.dWeights.set(jnp.zeros(self.shape)) # dW
        self.dBiases.set(jnp.zeros((1, self.shape[1]))) # db
        self.dW_acc.set(jnp.zeros(self.shape)) # dW_acc
        self.db_acc.set(jnp.zeros((1, self.shape[1]))) # db_acc

    @classmethod
    def help(cls): ## component help function
        properties = {
            "synapse_type": "HebbianSynapse - performs an adaptable synaptic "
                            "transformation of inputs to produce output signals; "
                            "synapses are adjusted via two-term/factor Hebbian adjustment"
        }
        compartment_props = {
            "inputs":
                {"inputs": "Takes in external input signal values",
                 "pre": "Pre-synaptic statistic for Hebb rule (z_j)",
                 "post": "Post-synaptic statistic for Hebb rule (z_i)",
                 "eta": "Dynamic learning rate modulator",
                 "sign_value": "Dynamic directional/phase scaling factor",
                 "apply_update": "Flag (>0.5) controlling whether accumulated updates are applied"},
            "states":
                {"weights": "Synapse efficacy/strength parameter values",
                 "biases": "Base-rate/bias parameter values",
                 "dW_acc": "Multi-phase accumulated weight adjustment matrix",
                 "db_acc": "Multi-phase accumulated bias adjustment vector",
                 "key": "JAX PRNG key"},
            "analytics":
                {"dWeights": "Synaptic weight value adjustment matrix produced at time t",
                "dBiases": "Synaptic bias/base-rate value adjustment vector produced at time t"},
            "outputs":
                {"outputs": "Output of synaptic transformation"},
        }
        hyperparams = {
            "shape": "Shape of synaptic weight value matrix; number inputs x number outputs",
            "batch_size": "Batch size dimension of this component",
            "weight_init": "Initialization conditions for synaptic weight (W) values",
            "bias_init": "Initialization conditions for bias/base-rate (b) values",
            "g_conduct_factor": "Conductance level scaling factor (applied to output of transformation)",
            "p_conn": "Probability of a connection existing (otherwise, it is masked to zero)",
            "is_nonnegative": "Should synapses be constrained to be non-negative post-updates?",
            "sign_value": "Initial scalar flipping constant -- changes direction to Hebbian descent if < 0",
            "eta": "Initial global learning rate",
            "pre_wght": "Pre-synaptic weighting coefficient (q_pre)",
            "post_wght": "Post-synaptic weighting coefficient (q_post)",
            "w_bound": "Soft synaptic bound applied to synapses post-update",
            "prior": "prior name and value for synaptic updating prior",
            "avg_batch": "Normalize Hebbian updates by mini-batch size (Default: False)",
            "optim_type": "Choice of optimizer to adjust synaptic weights"
        }
        info = {cls.name: properties,
                "compartments": compartment_props,
                "dynamics": "outputs = [(W * Rscale) * inputs] + b ;"
                            "dW_{ij}/dt = eta * [(z_j * q_pre) * (z_i * q_post)] - g(W_{ij}) * prior_lmbda",
                "hyperparameters": hyperparams}
        return info


if __name__ == '__main__':
    from ngcsimlib.context import Context
    with Context("Bar") as bar:
        Wab = HebbianSynapse("Wab", (2, 3), 0.0004, optim_type='adam',
                             sign_value=-1.0, prior=("l1l2", 0.001))
    print(Wab)
    print(Wab.opt_params.get())

