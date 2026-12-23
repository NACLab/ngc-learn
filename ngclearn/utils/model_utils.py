"""
General modeling utility routines and co-routines. This contains useful
commonly jit-i-fied mathematical functions and operations needed to design
and develop ngc-learn internal components.
"""
import jax
from jax import numpy as jnp, grad, jit, vmap, random, lax, nn
from jax.lax import scan as _scan
import os, sys
from functools import partial
import numpy as np

def tensorstats(tensor):
    """
    Prints tensor statistics (debugging tool).

    Args:
        tensor: argument tensor object to examine

    Returns:
        useful statistics to print to I/O
    """
    if isinstance(tensor, (np.ndarray, jax.Array, jnp.ndarray)):
        _tensor = np.asarray(tensor)
        return {
            'mean': _tensor.mean(),
            'std': _tensor.std(),
            'mag': np.abs(_tensor).max(),
            'min': _tensor.min(),
            'max': _tensor.max(),
        }
    elif isinstance(tensor, (list, tuple, dict)):
        try:
            values, _ = jax.tree.flatten(jax.tree.map(lambda x: x.flatten(), tensor))
            values = np.asarray(np.stack(values))
            return {
                'mean': values.mean(),
                'std': values.std(),
                'mag': np.abs(values).max(),
                'min': values.min(),
                'max': values.max(),
            }
        except:
            return None
    else:
        return None

def pull_equations(controller):
    """
    Extracts the dynamics string of this controller (model/system).

    Args:
        controller: model/system to extract dynamics equation(s) from

    Returns:
        string containing this model/system's dynamics equation(s)
    """
    eqn_set = ""
    for _name in controller.components:
        component = controller.components[_name]
        ## determine if component has an equation and pull it out if so
        for attr in dir(component):
            if not callable(getattr(component, attr)) and not attr.startswith("__"):
                if attr == "equation":
                    eqn = "{}".format(attr) ## extract defined equation
                    eqn_set = "{}\n{}:  {}".format(_name, eqn)
    return eqn_set

def create_function(fun_name, args=None):
    """
    Activation function creation routine.

    Args:
        fun_name: string name of activation function to produce;
            Currently supports: "tanh", "bkwta" (binary K-winners-take-all), "sigmoid", "relu", "lrelu", "relu6",
            "elu", "silu", "gelu",  "softplus", "softmax", "unit_threshold", "heaviside", "identity"

    Returns:
        function fx, first derivative of function (w.r.t. input) dfx
    """
    fx = None ## the function
    dfx = None ## the first derivative of function w.r.t. its input
    if fun_name == "tanh":
        fx = tanh
        dfx = d_tanh
    elif fun_name == "bkwta":
        ## NOTE: this requires an auxiliary arg to be set
        ##       which means this only supports binary WTA 
        fx = bkwta ## nWTA=1
        ## NOTE: this is an improper derivative proxy
        dfx = bkwta #d_identity
    elif fun_name == "sine":
        fx = sine
        dfx = d_sine
    elif fun_name == "sigmoid":
        fx = sigmoid
        dfx = d_sigmoid
    elif fun_name == "hard_sigmoid":
        fx = hard_sigmoid
        dfx = d_hard_sigmoid
    elif fun_name == "relu":
        fx = relu
        dfx = d_relu
    elif fun_name == "lrelu":
        fx = lrelu
        dfx = d_lrelu
    elif fun_name == "relu6":
        fx = relu6
        dfx = d_relu6
    elif fun_name == "elu":
        fx = elu
        dfx = d_elu
    elif fun_name == "silu": # NOTE: this is also the swish function
        fx = silu
        dfx = d_silu
    elif fun_name == "gelu":
        fx = gelu
        dfx = d_gelu
    elif fun_name == "telu":
        fx = telu
        dfx = d_telu
    elif fun_name == "softplus":
        fx = softplus
        dfx = d_softplus
    elif fun_name == "softmax":
        fx = softmax
        dfx = d_softmax ## NOTE: this yields a Jacobian tensor Jx
    elif fun_name == "unit_threshold":
        fx = threshold ## default threshold is 1 (thus unit)
        dfx = d_threshold ## NOTE: STE approximation
    elif "heaviside" in fun_name:
        fx = heaviside
        dfx = d_heaviside ## NOTE: STE approximation
    elif fun_name == "identity":
        fx = identity
        dfx = d_identity
    else: ## throw exception for un-supported activation
        raise RuntimeError(
            "Activation function (" + fun_name + ") is not recognized/supported!"
        )
    return fx, dfx

@partial(jit, static_argnums=[1])
def bkwta(x, nWTA=5): ## binarized k-winner-take-all function
    """
    The binarized K winner-take-all (K-WTA) function:

    Args:
        x: input (tensor) value (real-valued)

    Returns:
        output (tensor) value (binary values)
    """
    values, indices = lax.top_k(x, nWTA) # Note: we do not care to sort the indices
    kth = jnp.expand_dims(jnp.min(values,axis=1),axis=1) # must do comparison per sample in potential mini-batch
    topK = jnp.greater_equal(x, kth).astype(jnp.float32) # cast booleans to floats
    return topK

@partial(jit, static_argnums=[2, 3, 4])
def normalize_matrix(data, wnorm, order=1, axis=0, scale=1.):
    """
    Normalizes the values in matrix to have a particular norm across each vector span.

    Args:
        data: (2D) data matrix to normalize

        wnorm: target norm for each row/column of data matrix

        order: order of norm to use in normalization (Default: 1);
            note that `ord=1` results in the L1-norm, `ord=2` results in the L2-norm

        axis: 0 (apply to column vectors), 1 (apply to row vectors)

        scale: step modifier to produce the projected matrix (Unused)

    Returns:
        a normalized value matrix
    """
    if order == 2: ## denominator is L2 norm
        wOrdSum = jnp.maximum(jnp.sqrt(jnp.sum(jnp.square(data), axis=axis, keepdims=True)), 1e-8)
    else: ## denominator is L1 norm
        wOrdSum = jnp.maximum(jnp.sum(jnp.abs(data), axis=axis, keepdims=True), 1e-8)
    m = (wOrdSum == 0.).astype(dtype=jnp.float32)
    wOrdSum = wOrdSum * (1. - m) + m #wAbsSum[wAbsSum == 0.] = 1.
    _data = data * (wnorm/wOrdSum)
    #d_data = ((wnorm/wOrdSum) - 1.) * data
    #_data = data + d_data * scale
    return _data

@jit
def clamp_min(x, min_val):
    """
    Clamps values in data x that exceed a minimum value to that value.

    Args:
        x: data to lower-bound clamp

        min_val: minimum value threshold

    Returns:
        x with minimum clamped values
    """
    mask = (x > min_val).astype(jnp.float32)
    _x = x * mask + (1. - mask) * min_val
    return _x

@jit
def clamp_max(x, max_val):
    """
    Clamps values in data x that exceed a maximum value to that value.

    Args:
        x: data to upper-bound clamp

        max_val: maximum value threshold

    Returns:
        x with maximum clamped values
    """
    # condition = torch.bitwise_or(torch.le(a, max), a_isnan)  # type: ignore[arg-type]
    #a = torch.where(condition, a, max)
    mask = (x < max_val).astype(jnp.float32)
    _x = x * mask + (1. - mask) * max_val
    return _x

@jit
def one_hot(P):
    """
    Converts a matrix of probabilities to a corresponding binary one-hot matrix
    (each row is a one-hot encoding).

    Args:
        P: a probability matrix where each row corresponds to a particular
            data probability vector

    Returns:
        the one-hot encoding (matrix) of probabilities in P
    """
    nC = P.shape[1] # compute number of dimensions/classes
    p_t = jnp.argmax(P, axis=1)
    return nn.one_hot(p_t, num_classes=nC, dtype=jnp.float32)

@partial(jit, static_argnums=[1, 2])
def chebyshev_norm(d, axis=-1, keepdims=False):
    """
    Calculate the Chebyshev distance between two tensor-arrays.

    Args:
        d: tensor d to measure against the origin

        axis: axis to measure distance between the two tensors

        keepdims: preserve dimensions of d

    Returns:
        the Chebyshev distance (values) within d
    """
    abs_diff = jnp.abs(d) ## d could be (a - b) externally
    dist_vals = jnp.max(abs_diff, axis=axis, keepdims=keepdims)
    return dist_vals

@partial(jit, static_argnums=[2])
def sample_values_by_group(skey, values, n_groups): ## multi-group value sampling co-routine 
    s = values
    K = n_groups
    batch_size, num_neurons = s.shape
    L = num_neurons // K
    s_reshaped = s.reshape((batch_size, K, L))
    m_switch = (jnp.sum(s_reshaped, axis=2, keepdims=True) > 0.).astype(jnp.float32)
    rS = s_reshaped * random.uniform(skey, s_reshaped.shape)
    winning_indices = jnp.argmax(rS, axis=2)
    rS_one_hot = nn.one_hot(winning_indices, num_classes=L, dtype=jnp.float32)
    s_partitioned = s_reshaped * (1. - m_switch) + rS_one_hot * m_switch
    return s_partitioned.reshape((batch_size, num_neurons))

@jit
def binarize(data, threshold=0.5):
    """
    Converts the vector *data* to its binary equivalent. 

    Args:
        data: the data to binarize (real-valued)

        threshold: the cut-off point for 0, i.e., if threshold = 0.5, then any
            number/value inside of data < 0.5 is set to 0, otherwise, it is set
            to 1.0

    Returns:
        the binarized equivalent of "data"
    """
    return (data > threshold).astype(jnp.float32)

@jit
def identity(x):
    """
    The identity function: x = f(x).

    Args:
        x: input (tensor) value

    Returns:
        output (tensor) value
    """
    return x + 0

@jit
def d_identity(x):
    """
    Derivative of the identity function.

    Args:
        x: input (tensor) value

    Returns:
        output (tensor) derivative value (with respect to input argument)
    """
    return x * 0 + 1.

@jit
def relu(x):
    """
    The linear rectifier: max(0, x) = f(x).

    Args:
        x: input (tensor) value

    Returns:
        output (tensor) value
    """
    return nn.relu(x)

@jit
def d_relu(x):
    """
    Derivative of the linear rectifier.

    Args:
        x: input (tensor) value

    Returns:
        output (tensor) derivative value (with respect to input argument)
    """
    return (x >= 0.).astype(jnp.float32)

@jit
def telu(x):
    """
    The hyperbolic tangent exponential linear (TeLU) function:

    | f(x) = x * tanh(e^x)

    This was proposed by Fernandez and Mali 24 in:

    | https://arxiv.org/abs/2412.20269 and in,
    | https://arxiv.org/abs/2402.02790

    Args:
        x: input (tensor) value

    Returns:
        output (tensor) value
    """
    return x * jnp.tanh(jnp.exp(x))

@jit
def d_telu(x):
    """
    Derivative of the hyperbolic tangent exponential linear (TeLU) function.
    Effectively, this is formally:

    | f'(x) = tanh(e^x) + x * e^x * (1 - tanh^2(e^x))

    Args:
        x: input (tensor) value

    Returns:
        output (tensor) derivative value (with respect to input)
    """
    ex = jnp.exp(x)
    tanh_ex = jnp.tanh(ex)
    return tanh_ex + x * ex * (1.0 - tanh_ex ** 2)

@jit
def sine(x, omega_0=30):
    """
    The sine function, parameterized by frequency `omega`:

    | f(x) = sin(x * omega_0).

    Args:
        x: input (tensor) value

    Returns:
        output (tensor) value
    """
    return jnp.sin(omega_0 * x)

@jit
def d_sine(x, omega_0=30):
    """
    The derivative of the sine function: 
    
    | f'(x) = frequency * cos(x * frequency); where frequency = omega_0

    Args:
        x: input (tensor) value

    Returns:
        output (tensor) derivative value (with respect to input)
    """
    return omega_0 * jnp.cos(omega_0 * x)

    
@jit
def tanh(x):
    """
    The hyperbolic tangent function.

    Args:
        x: input (tensor) value

    Returns:
        output (tensor) value
    """
    return nn.tanh(x)

@jit
def d_tanh(x):
    """
    Derivative of the hyperbolic tangent function.

    Args:
        x: input (tensor) value

    Returns:
        output (tensor) derivative value (with respect to input argument)
    """
    tanh_x = nn.tanh(x)
    return -(tanh_x * tanh_x) + 1.0

@jit
def inverse_tanh(x):
    """
    The inverse hyperbolic tangent.

    Args:
        x: data to transform via inverse hyperbolic tangent

        clip_bound: pre-processing lower/upper bounds to enforce on data
            before applying inverse hyperbolic tangent

    Returns:
        x transformed via inverse hyperbolic tangent
    """
    #m = 0.5 * log ( (ones(size(x)) + x) ./ (ones(size(x)) - x))
    return jnp.log((1. + x)/(1. - x))

@jit
def lrelu(x): ## activation fx
    """
    The leaky linear rectifier: max(0, x) if x >= 0, 0.01 * x if x < 0 = f(x).

    Args:
        x: input (tensor) value

    Returns:
        output (tensor) value
    """
    return nn.leaky_relu(x)

@jit
def d_lrelu(x): ## deriv of fx (dampening function)
    """
    Derivative of the leaky linear rectifier.

    Args:
        x: input (tensor) value

    Returns:
        output (tensor) derivative value (with respect to input argument)
    """
    m = (x >= 0.).astype(jnp.float32)
    dx = m + (1. - m) * 0.01
    return dx

@jit
def relu6(x):
    """
    The linear rectifier upper bounded at the value of 6: min(max(0, x), 6.).

    Args:
        x: input (tensor) value

    Returns:
        output (tensor) value
    """
    return nn.relu6(x)

@jit
def d_relu6(x):
    """
    Derivative of the bounded leaky linear rectifier (upper bounded at 6).

    Args:
        x: input (tensor) value

    Returns:
        output (tensor) derivative value (with respect to input argument)
    """
    # df/dx = 1 if 0<x<6 else 0
    # I_x = (z >= a_min) *@ (z <= b_max) //create an indicator function  a = 0 b = 6
    #Ix1 = (x > 0.).astype(jnp.float32) #tf.cast(tf.math.greater_equal(x, 0.0),dtype=tf.float32)
    Ix1 = (x >= 0.).astype(jnp.float32)
    Ix2 = (x <= 6.).astype(jnp.float32) #tf.cast(tf.math.less_equal(x, 6.0),dtype=tf.float32)
    Ix = Ix1 * Ix2
    return Ix

@jit
def softplus(x):
    """
    The softplus elementwise function:

    | f(x) = ln(1 + exp(-x))

    Args:
        x: input (tensor) value

    Returns:
        output (tensor) value
    """
    return nn.softplus(x)

@jit
def d_softplus(x):
    """
    Derivative of the softplus function.

    Args:
        x: input (tensor) value

    Returns:
        output (tensor) derivative value (with respect to input argument)
    """
    ## d/dx of softplus = logistic sigmoid
    return sigmoid(x) #nn.sigmoid(x)

@jit
def threshold(x, thr=1.):
    """
    The threshold function (or Heaviside but with a non-zero boundary):

    | f(x) = 1 if x >= thr, otherwise 0 (for x < thr)

    Args:
        x: input (tensor) value

    Returns:
        output (tensor) value
    """
    return (x >= thr).astype(jnp.float32)

@jit
def d_threshold(x, thr=1.):
    """
    Derivative of the threshold function; specifically, this employs the
    straight-through estimator (STE) as a proxy/surrogate derivative instead.

    Args:
        x: input (tensor) value

    Returns:
        output (tensor) derivative value (with respect to input argument)
    """
    return x * 0. + 1. ## NOTE: straight-thru estimator (STE)

@jit
def heaviside(x):
    """
    The Heaviside function:

    | f(x) = 1 if x >= 0, otherwise 0 (for x < 0)

    Args:
        x: input (tensor) value

    Returns:
        output (tensor) value
    """
    return (x >= 0.).astype(jnp.float32)

@jit
def d_heaviside(x):
    """
    Derivative of the Heaviside function; specifically, this employs the 
    straight-through estimator (STE) as a proxy/surrogate derivative instead. 

    Args:
        x: input (tensor) value

    Returns:
        output (tensor) derivative value (with respect to input argument)
    """
    return x * 0. + 1. ## NOTE: straight-thru estimator (STE)

@jit
def sigmoid(x):
    """
    The sigmoid / logistic-link function: 

    | f(x) = 1/(1 + exp(-x)

    Args:
        x: input (tensor) value

    Returns: 
        output (tensor) value
    """
    sigm_x = 1./ (1. + jnp.exp(-x))
    return sigm_x #nn.sigmoid(x)

@jit
def d_sigmoid(x):
    """
    Derivative of the sigmoid / logistic-link function.

    Args:
        x: input (tensor) value

    Returns:
        output (tensor) derivative value (with respect to input argument)
    """
    sigm_x = sigmoid(x) #nn.sigmoid(x) ## pre-compute once
    return sigm_x * (1. - sigm_x)

def inverse_sigmoid(x, clip_bound=0.03): ## wrapper call for naming convention ease
    return inverse_logistic(x, clip_bound=clip_bound)

@jit
def inverse_logistic(x, clip_bound=0.03):
    """
    The inverse logistic link - the logit function.

    Args:
        x: data to transform via inverse logistic function

        clip_bound: pre-processing lower/upper bounds to enforce on data
            before applying inverse logistic

    Returns:
        x transformed via inverse logistic function
    """
    x_ = x
    if clip_bound > 0.0:
        x_ = jnp.clip(x_, clip_bound, 1.0 - clip_bound)
    return jnp.log( x_/((1.0 - x_) + 1e-6) )

@jit
def hard_sigmoid(x): ## Scellier & Bengio (2017) hard-sigmoid: clip(x, 0, 1)
    return jnp.where(x < 0.0, 0.05 * x, jnp.where(x > 1.0, 1.0 + 0.05 * (x - 1.0), x))
    #return jnp.clip(0.5 * x + 0.5, 0.0, 1.0)
    #return jnp.clip(x, 0.0, 1.0)

@jit
def d_hard_sigmoid(x):
    return jnp.where((x >= 0.0) & (x <= 1.0), 1.0, 0.05)
    #return jnp.where((x >= -1.0) & (x <= 1.0), 0.5, 0.0)
    #return jnp.where((x >= 0.0) & (x <= 1.0), 1.0, 0.0)

@jit
def swish(x, beta):
    """
    Applies the Swish parameterized activation, proposed in Ramachandran et al., 2017
    ("Searching for Activation Functions").

    Args:
        x: data to transform via inverse logistic function

        beta: coefficient/parameters to weight input x by

    Returns:
        output of the Swish activation
    """
    return x * sigmoid(x * beta)

@jit
def d_swish(x, beta):
    # df/dx = beta * [ 1/(exp(-x) + 1) + (exp(-x) * x) / (exp(-x) + 1)^2]
    # df/dx = beta * sigmoid(x * beta) * (1 - sigmoid(x) * beta)
    # exp_neg_x = jnp.exp(-x)
    # _x = (1./(exp_neg_x + 1.)) + (exp_neg_x * x)/jnp.square(exp_neg_x+1)
    # return _x * beta
    return sigmoid(x * beta) + beta * x * d_sigmoid(x * beta)


@jit
def silu(x):
    """
    Applies the sigmoid-weighted linear unit (SiLU or SiL) activation. 
    Note that this is primarily a convenience wrapper function for 
    the `swish` activation.

    Args:
        x: data to transform via inverse logistic function

    Returns:
        output of the Swish activation
    """
    return swish(x, beta=1.)

@jit
def d_silu(x):
    return d_swish(x, beta=1.)

@jit
def gelu(x):
    """
    Applies the Gaussian Error Linear Unit (GeLU) activation 
    (specifically, a fast approximation is used via a weighted `swish`).

    Args:
        x: data to transform via inverse logistic function

    Returns:
        output of the GeLU activation
    """
    return swish(x, beta=1.702) ## approximate GeLU # beta=1.4

@jit
def d_gelu(x):
    # df/dx = 1.702 * [ 1/(exp(-x) + 1) + (exp(-x) * x) / (exp(-x) + 1)^2]
    return d_swish(x, beta=1.702) # beta=1.4

@jit
def elu(x, alpha=1.):
    """
    Applies the exponential linear unit (ELU) activation.

    Args:
        x: data to transform via inverse logistic function

        alpha: coefficient/parameters to weight input x by

    Returns:
        output of the GeLU activation
        """
    mask = x >= 0. ## pre-compute mask
    return x * mask + ((jnp.exp(x) - 1) * alpha) * (1. - mask)

@jit
def d_elu(x, alpha=1.):
    mask = (x >= 0.)
    return mask + (1. - mask) * (jnp.exp(x) * alpha)

@jit
def softmax(x, tau=0.0):
    """
    Softmax function with overflow control built in directly. Contains optional
    temperature parameter to control sharpness
    (tau > 1 softens probs, < 1 sharpens --> 0 yields point-mass).

    Args:
        x: a (N x D) input argument (pre-activity) to the softmax operator

        tau: probability sharpening/softening factor, if > 0.; else, <= 0 disables
            this (Default: 0.)

    Returns:
        a (N x D) probability distribution output block
    """
    #if tau > 0.0:
    #    x = x / tau
    _m = tau > 0.
    _tau = tau * _m + (1. - _m) ## sets _tau=1 if tau <= 0
    x = x * (1./ _tau)
    max_x = jnp.max(x, axis=1, keepdims=True)
    exp_x = jnp.exp(x - max_x)
    return exp_x / jnp.sum(exp_x, axis=1, keepdims=True)

@partial(jit, static_argnums=[2])
def d_softmax(x, tau=0., vmap_form=False): ## temperature-controlled softmax derivative co-routine
    """
    Derivative of the softmax function. 
    Note that this returns specifically the Jacobian tensor `Jx` of softmax(x) w.r.t. 
    potential batch set of vectors (one per row).

    Args:
        x: input (tensor) value (B x D)

        vmap_form: optional algorithm switch flag; if True, `Jx` is computed using 
            Jax vmap (Default: False) 

    Returns:
        output (tensor) derivative values (Jacobian with respect to input argument; B x D x D)
    """
    _m = tau > 0.
    _tau = tau * _m + (1. - _m) ## sets _tau=1 if tau <= 0
    Jx = 0. ## d_softmax(x)/d_x is a Jacobian matrix per sample
    ## caclulate softmax along feature dimension (axis=-1)
    s = softmax(x, tau=_tau) # nn.softmax(x, axis=-1) ## (BxD)
    if not vmap_form: ### use pure tensorized batch-identity trick algorithm
        diag_s = jnp.expand_dims(s, axis=-1) * jnp.eye(s.shape[-1]) ## Shape: (BxDx1) * (1xDxD) => (BxDxD)
        ## batched outer(s, s) ~> outer product for each batch vector
        outer_s = jnp.expand_dims(s, axis=-1) * jnp.expand_dims(s, axis=-2) ## (BxDx1) * (Bx1xD) => (BxDxD)
        Jx = (diag_s - outer_s) * (1. / _tau)
    else: ### switch to vmap algorithm
        ## calc outer product using einsum (clean and readable)
        outer_s = jnp.einsum('bi,bj->bij', s, s) ## (BxDxD)
        ## fast batched diagonal insertion via a diagonal mask
        d = s.shape[-1]
        diag_indices = jnp.arange(d)
        ## jax.at subtracts outer product from diagonal
        ## (s - s^2) for diagonal, (-s_i s_j) for off-diagonal
        ## avoids constructing a giant identity matrix
        jacobian = -outer_s
        ## vmap over index updates across batch
        def add_diag(J_matrix, s_vector):
            return J_matrix.at[diag_indices, diag_indices].add(s_vector)  
        Jx = ( jax.vmap(add_diag)(jacobian, s) ) * (1. / _tau)
    return Jx ## return full, final Jacobian

@jit
def threshold_soft(x, lmbda):
    """
    A soft threshold routine applied to each dimension of input. 
    (Note that this function does not contain a complementary derivative.)

    Args:
        x: data to apply threshold function over

        lmbda: scalar to control strength/influence of thresholding

    Returns:
        thresholded x
    """
    # soft thresholding fx - S(x) = (|x| - lmbda) *@ sign(x)
    ## legacy ngclearn: tf.math.maximum(x - lmbda, 0.) - tf.math.maximum(-x - lmbda, 0.)
    return jnp.maximum(x - lmbda, 0.) - jnp.maximum(-x - lmbda, 0.)

@jit
def threshold_cauchy(x, lmbda):
    """
    A Cauchy distributional threshold routine applied to each dimension of input. 
    (Note that this function does not contain a complementary derivative.)

    Args:
        x: data to apply threshold function over

        lmbda: scalar to control strength/influence of Cauchy thresholding

    Returns:
        thresholded x
    """
    # threshold function based on that proposed in: https://arxiv.org/abs/2003.12507
    inner_term = jnp.sqrt(jnp.maximum(jnp.square(x) - lmbda), 0.)
    f = (x + inner_term) * 0.5
    g = (x - inner_term) * 0.5
    term1 = f * (x >= lmbda).astype(jnp.float32) ## f * (x >= lmda)
    term2 = g * (x <= -lmbda).astype(jnp.float32) ## g * (x <= -lmda)
    return term1 + term2

@jit
def layer_normalize(x, shift=0., scale=1.):
    """
    Applies layer normalization to input data `x`

    Args:
        x: data to apply threshold function over

        shift: the compensating mean/shift factor/parameters (to undo mean subtraction)

        scale: the compensating re-scaling factor/parameters (to undo standard deviation division)

    Returns:
        layer-normalized data samples `x`
    """
    xmu = jnp.mean(x, axis=1, keepdims=True)
    xsigma = jnp.sqrt(jnp.mean(jnp.square(x - xmu)).clip(min=1e-6)).clip(min=1e-6)
    _x = (x - xmu) / xsigma
    return _x * scale + shift

@jit
def drop_out(dkey, data, rate=0.0):
    """
    Applies a drop-out transform (i.e., a random number of elements will be dropped to zero) to an input matrix.

    Args:
        dkey: Jax randomness key for this operator

        data: input data to apply random/drop-out mask to

        rate: probability of a dimension being dropped

    Returns:
        output as well as binary mask
    """
    eps = random.uniform(dkey, shape=data.shape, minval=0.0, maxval=1.0)
    mask = (eps <= (1.0 - rate)).astype(jnp.float32)
    mask = mask * (1.0 / (1.0 - rate)) ## apply inverted dropout scheme
    output = data * mask
    return output, mask

@jit
def clip(x, min_val, max_val):
    return jnp.clip(x, min_val, max_val)

@jit
def d_clip(x, min_val, max_val):
    return jnp.where((x < min_val) | (x > max_val), 0.0, 1.0)

## block-matrix generation routine
def create_block_matrix(map_matrix, group_shape, alpha_inh=-1., alpha_exc=1.):
    nrows, ncols = map_matrix.shape
    gh, gw = group_shape
    block = jnp.eye(gh, gw) * alpha_exc - (1. - jnp.eye(gh, gw)) * alpha_inh
    gmat = []
    for r in range(nrows):
        row = []
        for c in range(ncols):
            element = map_matrix[r][c]
            if element > 0.:
                row.append(block)
            else:
                row.append(block * 0)
        row = jnp.concatenate(row, axis=1)
        gmat.append(row)
    gmat = jnp.concatenate(gmat, axis=0)
    return gmat

@partial(jit, static_argnums=[0])
def eye_wrapped(N, k, values):
    """
    Creates an N x N matrix with a wrapped off-diagonal.

    Args:
        N: Size of the square matrix (N x N)

        k: Diagonal offset (positive=above, negative=below)

        values: Array of values to place (length should match n)
    """
    matrix = jnp.zeros((N, N)) ## Create empty matrix
    row_indices = jnp.arange(N) ## Generate indices for the diagonal
    col_indices = (row_indices + k) % N ## Wrap column indices using modulo
    return matrix.at[row_indices, col_indices].set(values) ## Fill diagonal using efficient indexing

@partial(jit, static_argnums=[1, 2, 3, 4])
def normalize_block_matrix(
    matrix, block_size, order=2, axis=0, norm_targ=1.
):
    """
    Normalizes blocks within a block-matrix.

    Args:
        matrix: 2D JAX Array (M, N)

        block_size: block shape tuple (n_block_rows, n_block_cols)

        order: order (p) of p-norm

        axis: (relative) axis for normalization within block; 0 -> by rows, 1 -> by cols

        norm_targ: target p-norm value to enforce

    Returns:
        block-normalized (M, N) matrix
    """
    _tensor_axis = (2, 3) ## assume row-axis for normalization
    if axis == 1:
        _tensor_axis = 3 ## get col-axis for normalization
    elif axis == 0:
        _tensor_axis = 2 ## assume row-axis for normalization
    ## else, we leave row-axis as target for normalization
    M, N = matrix.shape
    r_blk, c_blk = block_size
    ## reshape to 4D to isolate blocks: (num_blocks_row, block_rows, num_blocks_col, block_cols)
    reshaped = matrix.reshape(M // r_blk, r_blk, N // c_blk, c_blk)
    ## transpose to group block data: (num_blocks_row, num_blocks_col, block_rows, block_cols)
    transposed = jnp.transpose(reshaped, (0, 2, 1, 3))
    # Calculate norm for each column "w/in" each block
    ## (over axis 2 -> block_rows); (over axis 3 -> block_cols)
    norms = jnp.linalg.norm(transposed, ord=order, axis=_tensor_axis, keepdims=True)
    #normalized_blocks = jnp.divide(transposed, norms + 1e-8) ## normalize (w/ safe-division)
    normalized_blocks = transposed * (norm_targ/(norms + 1e-8))
    ## reverse-transpose: (num_blocks_row, block_rows, num_blocks_col, block_cols)
    reverted = jnp.transpose(normalized_blocks, (0, 2, 1, 3))
    ## reshape back to original 2D shape (M, N)
    return reverted.reshape(M, N)

@partial(jit, static_argnums=[2, 3])
def quantile_lkwta(x, m, nWTA=20, clipval=-1.): ## local k-WTA
    """
    A quantile-based K-WTA function - NOTE: this is experimental and no guarantees are
    offered at this point.

    Args:
        x: data to apply quantile-KWTA function over

        m: masking tensor

        nWTA: number of winners

        clipval:

    Returns:
        y = KWTA(x)
    """
    ## expand to 3D tensor space and do logic in 3D
    _x = jnp.expand_dims(x, axis=1) ## B x 1 x D
    _M = jnp.expand_dims(m, axis=0)  ## 1 x 1 x D
    _x = _x * _M + (1. - _M) * (jnp.amin(_x) - 1.)
    threshold = jnp.quantile(
        _x, (_x.shape[2] - nWTA) / _x.shape[2], method='linear', axis=2, keepdims=True
    )
    topK = (_x >= threshold) * 1. ## Do thresholding
    topK = jnp.sum(topK, axis=1) * x
    # if clipval > 0.:
    #     topK = jnp.clip(topK, -clipval, clipval)
    return topK

@partial(jit, static_argnums=[2, 3])
def d_quantile_lkwta(x, m, nWTA=20, clipval=-1.): ## local k-WTA
    """
        First derivative of quantile-based K-WTA function with respect to its input
        - NOTE: this is experimental and no guarantees are
        offered at this point.

        Args:
            x: data to apply quantile-KWTA function over

            m: masking tensor

            nWTA: number of winners

            clipval:

        Returns:
            y = KWTA(x)
        """
    ## expand to 3D tensor space and do logic in 3D
    _x = jnp.expand_dims(x, axis=1)  ## B x 1 x D
    _M = jnp.expand_dims(m, axis=0)  ## 1 x 1 x D
    _x = _x * _M + (1. - _M) * (jnp.amin(_x) - 1.)
    threshold = jnp.quantile(
        _x, (_x.shape[2] - nWTA) / _x.shape[2], method='linear', axis=2, keepdims=True
    )
    topK = (_x >= threshold) * 1.  ## Do thresholding
    topK = jnp.sum(topK, axis=1) #* x
    return topK

@jit
def group_mean(x, masks):
    ## expand to 3D tensor space and do logic in 3D (avoids a for-loop over groups in mask)
    _x = jnp.expand_dims(x, axis=1)  ## B x 1 x D
    _M = jnp.expand_dims(masks, axis=0)  ## 1 x 1 x D
    x3D = _x * _M
    mu = jnp.sum(x3D, axis=2, keepdims=True) / jnp.sum(_M, axis=2, keepdims=True) ## calc means over axis 2 of 3D tensor
    mu = jnp.sum(mu * _M, axis=1) ## now contract back to 2D and smear group means to each dimension per group
    return mu

@partial(jit, static_argnums=[2])
def kwta(x, m, nWTA=1):
    return lkwta(x, m=m, nWTA=nWTA)

@partial(jit, static_argnums=[2])
def d_kwta(x, m, nWTA=1):
    return d_lkwta(x, m=m, nWTA=nWTA)

@partial(jit, static_argnums=[2, 3])
def lkwta(x, m, nWTA=1, clipval=-1.): ## local/group K-WTA
    """
    A group-based K-WTA function, i.e., local K-WTA (LKWTA), as proposed in:

    | Ororbia, Alexander, Karl Friston, and Rajesh PN Rao. "Meta-representational predictive coding: biomimetic
    | self-supervised learning." arXiv preprint arXiv:2503.21796 (2025).

    Args:
        x: data to apply quantile-KWTA function over

        m: masking tensor

        nWTA: number of winners

        clipval:

    Returns:
        y = LKWTA(x)
    """
    ## expand to 3D tensor space and do logic in 3D (avoids a for-loop over groups in mask)
    ## this is as efficient as lax.top_k can be made for batches
    _x = jnp.expand_dims(x, axis=1) ## B x 1 x D
    _M = jnp.expand_dims(m, axis=0)  ## 1 x 1 x D
    _x = _x * _M + (1. - _M) * (jnp.amin(_x) - 1.)
    values, indices = lax.top_k(_x, nWTA) # Note: we do not care to sort the indices
    ## go back to 2D matrix space
    kth = jnp.expand_dims(jnp.min(values, axis=(1, 2)), axis=1) # must do comparison per sample in potential mini-batch
    topK = jnp.greater_equal(x, kth).astype(jnp.float32)  # cast booleans to floats
    topK = topK * x
    if clipval > 0.:
        topK = jnp.clip(topK, -clipval, clipval)
    return topK

@partial(jit, static_argnums=[2, 3])
def d_lkwta(x, m, nWTA=1, clipval=-1.): ## derivative of local/group K-WTA w.r.t. input
    """
        Derivative of group-based K-WTA function with respect to its input. This function, local K-WTA (LKWTA),
         was proposed in:

        | Ororbia, Alexander, Karl Friston, and Rajesh PN Rao. "Meta-representational predictive coding: biomimetic
        | self-supervised learning." arXiv preprint arXiv:2503.21796 (2025).

        Args:
            x: data to apply quantile-KWTA function over

            m: masking tensor

            nWTA: number of winners

            clipval:

        Returns:
            y = LKWTA(x)
        """
    ## expand to 3D tensor space and do logic in 3D
    _x = jnp.expand_dims(x, axis=1) ## B x 1 x D
    _M = jnp.expand_dims(m, axis=0)  ## 1 x 1 x D
    _x = _x * _M + (1. - _M) * (jnp.amin(_x) - 1.)
    values, indices = lax.top_k(_x, nWTA) # Note: we do not care to sort the indices
    ## go back to 2D matrix space
    kth = jnp.expand_dims(jnp.min(values, axis=(1, 2)), axis=1) # must do comparison per sample in potential mini-batch
    topK = jnp.greater_equal(x, kth).astype(jnp.float32)  # cast booleans to floats
    return topK
