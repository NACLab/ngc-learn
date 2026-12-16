from jax import jit, numpy as jnp


@jit
def dS_popup(dW, W, S):
    """
    The edge-popup score update:
    | dS = (dW * W) * sign(S)

    Args:
        dW: synaptic update value
        W: synaptic weight value
        S: synaptic score value

    Returns:
        dS: score update value
    """
    return dW * W * jnp.sign(S)


@jit
def dS_identity(dW, W, S):
    """
    The identity score (S = W)
    | dS = dW

    Args:
        dW: synaptic update value
        W: synaptic weight value
        S: synaptic score value

    Returns:
        dS: score update value
    """
    return dW


@jit
def M_abs(S):
    """
    The absolute-value (magnitude) subnetwork selection (binary maksing)
    | M(S) = |S|

    Args:
        S: synaptic score value

    Returns:
        binary mask: subnetwork selection
    """
    return jnp.abs(S)



def get_score_fn(score_type="popup"):
    ## score type -> (score update dS (S = S + dS), subnet selection function M(S))
    return {
        "popup":(dS_popup,    M_abs),
        "LTH":  (dS_identity, M_abs),
    }[score_type]



def get_subnet(S, mask, score_type="popup", threshold=0., n_keep=None):
    """
    Select the sub-network, i.e., the n_keep synapses with the highest score criterion values.

    Args:
        S: synaptic score values (at time t)
        mask: synaptic weight masking matrix (same shape as S)
        score_type: score type or name (Default: "popup")
        threshold: pruning criteria (Default: 0.)
        n_keep: number of synapses to keep in the sub-network

    Returns:
        a binary mask / sub-network matrix (same shape as S)
    """
    _, M_fx = get_score_fn(score_type)
    S_map = jnp.where(mask > 0., M_fx(S), -jnp.inf)       ## Map active scores, suppress inactive ones
    if n_keep is not None:
        threshold = jnp.sort(S_map.flatten())[-n_keep]  ## n_keep-th highest mapped score
    return jnp.where(S_map >= threshold, 1., 0.)        ## prune synapses with scored under threshold








