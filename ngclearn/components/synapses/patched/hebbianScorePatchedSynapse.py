# %%

from jax import random
from ngclearn.utils.optim import get_opt_init_fn, get_opt_step_fn
from ngclearn.operations.score import get_score_fn
from ngclearn.utils.io_utils import save_pkl, load_pkl
from ngclearn.utils.distribution_generator import DistributionGenerator
from ngclearn import compilable
from ngclearn import Compartment
from ngclearn.components.synapses.patched import HebbianPatchedSynapse
from ngclearn.components.synapses.patched.patchedSynapse import _create_multi_patch_synapses


class HebbianScorePatchedSynapse(HebbianPatchedSynapse):
    """
    A synaptic cable that adjusts its efficacies via a two-factor Hebbian adjustment rule and,
    a score per synapse; unlike the ScorePatchedSynapse, the scores do not gate the synaptic
    transform, but they rank them, to prune synapses according to their scores.

    | --- Synapse Compartments: ---
    | inputs - input (takes in external signals)
    | outputs - output signals (transformation induced by synapses)
    | weights - current value matrix of synaptic efficacies
    | biases - current value vector of synaptic bias values
    | key - JAX PRNG key
    | --- Synaptic Plasticity Compartments: ---
    | pre - pre-synaptic signal to drive first term of Hebbian update (takes in external signals)
    | post - post-synaptic signal to drive 2nd term of Hebbian update (takes in external signals)
    | scores - current value matrix of synaptic scores
    | dWeights - current delta matrix containing changes to be applied to synaptic efficacies
    | dBiases - current delta vector containing changes to be applied to bias values
    | opt_params - locally-embedded optimizer statistics (e.g., Adam 1st/2nd moments if adam is used)
    | opt_params_s - locally-embedded optimizer statistics of the synaptic scores

    Args:
        name: the string name of this cell

        shape: tuple specifying shape of this synaptic cable (usually a 2-tuple
            with number of inputs by number of outputs)

        n_patch: The number of patches in each layer (Default: 1 similar functionality as DenseSynapse)

        stride_shape: Stride shape of overlapping synaptic weight value matrix
            (Default: (0, 0))

        eta: global learning rate (of the synaptic efficacies); if set to 0, the weights become frozen

        eta_s: global learning rate of the synaptic scores (Default: 0.)

        weight_init: a kernel to drive initialization of this synaptic cable's values;
            typically a tuple with 1st element as a string calling the name of
            initialization to use

        bias_init: a kernel to drive initialization of biases for this synaptic cable
            (Default: None, which turns off/disables biases)

        score_init: a kernel to drive initialization of this synaptic cable's scores values;
            typically a tuple with 1st element as a string calling the name of
            initialization to use

        score_type: score update and selection criterion dS to use (Default: "popup");
            supported types include "popup" and "LTH"

        block_mask: weight mask matrix

        w_bound: maximum weight to softly bound this cable's value matrix to; if
            set to 0, then no synaptic value bounding will be applied

        is_nonnegative: enforce that synaptic efficacies are always non-negative
            after each synaptic update (if False, no constraint will be applied)

        prior: a kernel to drive prior of this synaptic cable's values;
            typically a tuple with 1st element as a string calling the name of
            prior to use and 2nd element as a floating point number
            calling the prior parameter lambda (Default: (None, 0.))
            currently it supports "l1" or "lasso" or "l2" or "ridge" or "l1l2" or "elastic_net".

        sign_value: multiplicative factor to apply to final synaptic update before
            it is applied to synapses; this is useful if gradient descent style
            optimization is required (as Hebbian rules typically yield
            adjustments for ascent)

        optim_type: optimization scheme to physically alter synaptic (and score) values
            once an update is computed (Default: "sgd"); supported schemes
            include "sgd" and "adam"

        pre_wght: pre-synaptic weighting factor (Default: 1.)

        post_wght: post-synaptic weighting factor (Default: 1.)

        resist_scale: a fixed scaling factor to apply to synaptic transform
            (Default: 1.), i.e., yields: out = ((W * Rscale) * in) + b

        p_conn: probability of a connection existing (default: 1.); setting
            this to < 1. will result in a sparser synaptic structure

        batch_size: the size of each mini batch
    """

    def __init__(
            self, name, shape, n_patch=1, stride_shape=(0,0), eta=0., eta_s=0., weight_init=None, bias_init=None,
            score_init=None, score_type="popup", block_mask=None, w_bound=1., is_nonnegative=False,
            prior=(None, 0.), sign_value=1., optim_type="sgd", pre_wght=1., post_wght=1., p_conn=1.,
            resist_scale=1., batch_size=1, **kwargs
    ):
        super().__init__(
            name, shape, n_patch=n_patch, stride_shape=stride_shape, eta=eta, weight_init=weight_init,
            bias_init=bias_init, block_mask=block_mask, w_bound=w_bound, is_nonnegative=is_nonnegative,
            prior=prior, sign_value=sign_value, optim_type=optim_type, pre_wght=pre_wght, post_wght=post_wght,
            p_conn=p_conn, resist_scale=resist_scale, batch_size=batch_size, **kwargs
        )

        ## synaptic score properties and characteristics
        self.score_type = score_type
        self.eta_s = eta_s
        if score_init is None and score_type == "LTH": ## Mask = M(S) = |W|
            scores = self.weights.get()                ## S = W
        else:
            if score_init is None:
                score_init = DistributionGenerator.fan_in_uniform()
            ##########################
            _, *subkeys = random.split(self.key.get(), 4)
            scores, _, _ = _create_multi_patch_synapses(key=subkeys[0],
                                                        shape=shape,
                                                        n_patch=self.n_patch,
                                                        patch_stride=self.patch_stride,
                                                        init_type=score_init
                                                        )
        self.scores = Compartment(scores)
        ## a second optimizer adjusts the scores (at their own learning rate) alongside the synaptic efficacies
        self.opt_s = get_opt_step_fn(optim_type, eta=self.eta_s)
        self.opt_params_s = Compartment(get_opt_init_fn(optim_type)([self.scores.get()]), auto_save=False)

    def save(self, directory: str):
        super().save(directory)
        # Also save the score optimizer parameters
        save_pkl(directory, self.name + "_opt_params_s", self.opt_params_s.get())

    def load(self, directory: str):
        super().load(directory)
        # load the score optimizer parameters in a custom way
        self.opt_params_s.set(load_pkl(directory, self.name + "_opt_params_s"))

    @compilable
    def evolve(self):
        # Get the variables
        pre = self.pre.get()
        post = self.post.get()
        weights = self.weights.get()
        biases = self.biases.get()
        scores = self.scores.get()
        opt_params = self.opt_params.get()
        opt_params_s = self.opt_params_s.get()

        ## calculate synaptic update values
        dWeights, dBiases = HebbianPatchedSynapse._compute_update(
            self.block_mask, self.w_bound, self.is_nonnegative, self.sign_value, self.prior_type, self.prior_lmbda,
            self.pre_wght, self.post_wght, pre, post, weights
        )
        ## calculate synaptic score update values
        dS_fx, _ = get_score_fn(self.score_type)
        dScores = dS_fx(dWeights, weights, scores)
        ## conduct a step of optimization - get newly evolved synaptic weight value matrix
        if self.bias_init != None:
            opt_params, [weights, biases] = self.opt(opt_params, [weights, biases], [dWeights, dBiases])
        else:
            # ignore db since no biases configured
            opt_params, [weights] = self.opt(opt_params, [weights], [dWeights])
        ## conduct a step of optimization - get newly evolved synaptic score value matrix
        opt_params_s, [scores] = self.opt_s(opt_params_s, [scores], [dScores])
        ## ensure synaptic efficacies adhere to constraints
        weights = HebbianPatchedSynapse._enforce_constraints(
            weights, self.block_mask, self.w_bound, is_nonnegative=self.is_nonnegative
        )

        # Update compartments
        self.opt_params.set(opt_params)
        self.opt_params_s.set(opt_params_s)
        self.weights.set(weights)
        self.biases.set(biases)
        self.scores.set(scores)
        self.dWeights.set(dWeights)
        self.dBiases.set(dBiases)

    @classmethod
    def help(cls): ## component help function
        properties = {
            "synapse_type": "HebbianScorePatchedSynapse - performs an adaptable synaptic "
                            "transformation of inputs to produce output signals; "
                            "synapses are adjusted via two-term/factor Hebbian adjustment "
                            "and are each ranked by a score that is adjusted alongside them"
        }
        compartment_props = {
            "inputs":
                {"inputs": "Takes in external input signal values",
                 "project_input": "Takes in external input signal values",
                 "post_in": "Takes in external input signal values",
                 "pre": "Pre-synaptic statistic for Hebb rule (z_j)",
                 "post": "Post-synaptic statistic for Hebb rule (z_i)"},
            "states":
                {"weights": "Synapse efficacy/strength parameter values",
                 "scores": "Synapse score parameter values",
                 "biases": "Base-rate/bias parameter values",
                 "key": "JAX PRNG key"},
            "analytics":
                {"dWeights": "Synaptic weight value adjustment matrix produced at time t",
                 "dBiases": "Synaptic bias/base-rate value adjustment vector produced at time t"},
            "outputs":
                {"outputs": "Output of synaptic transformation",
                 "project_output": "Output of synaptic transformation",
                 "pre_out": "Output of synaptic transformation"
                 },
        }
        hyperparams = {
            "shape": "Overall shape of synaptic weight value matrix; number inputs x number outputs",
            "n_patch": "The number of patches in each layer",
            "stride_shape": "Stride shape of overlapping synaptic weight value matrix",
            "batch_size": "Batch size dimension of this component",
            "weight_init": "Initialization conditions for synaptic weight (W) values",
            "bias_init": "Initialization conditions for bias/base-rate (b) values",
            "score_init": "Initialization conditions for synaptic score (S) values",
            "score_type": "Choice of score update and selection criterion",
            "resist_scale": "Resistance level scaling factor (applied to output of transformation)",
            "p_conn": "Probability of a connection existing (otherwise, it is masked to zero)",
            "is_nonnegative": "Should synapses be constrained to be non-negative post-updates?",
            "sign_value": "Scalar `flipping` constant -- changes direction to Hebbian descent if < 0",
            "eta": "Global (fixed) learning rate",
            "eta_s": "Global (fixed) learning rate of the synaptic scores",
            "pre_wght": "Pre-synaptic weighting coefficient (q_pre)",
            "post_wght": "Post-synaptic weighting coefficient (q_post)",
            "w_bound": "Soft synaptic bound applied to synapses post-update",
            "prior": "prior name and value for synaptic updating prior",
            "block_mask": "weight mask matrix",
            "optim_type": "Choice of optimizer to adjust synaptic weights and scores"
        }
        info = {cls.__name__: properties,
                "compartments": compartment_props,
                "dynamics": "outputs = [(W * Rscale) * inputs] + b ;"
                            "dW_{ij}/dt = eta * [(z_j * q_pre) * (z_i * q_post)] - g(W_{ij}) * prior_lmbda ;"
                            "dS_{ij}/dt = eta_s * dWeights_{ij} (LTH) or "
                            "eta_s * dWeights_{ij} * W_{ij} * sign(S_{ij}) (popup)",
                "hyperparameters": hyperparams}
        return info







