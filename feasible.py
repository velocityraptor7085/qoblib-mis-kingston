"""Train PCE by maximizing expected independent-set size after conflict deletion."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


def multiply(matrix, x):
    if isinstance(matrix, np.ndarray):
        return np.einsum('ij,j->i', matrix, x)
    return matrix @ x


def objective(matrix, logits):
    """Negative expected survivors, and gradient with respect to inclusion logits.

    Select independently, then discard both endpoints of every selected edge.
    Survivor probabilities depend on all neighbors but expectation is additive.
    This product distribution is a training surrogate, not a quantum distribution.
    """
    p = expit(logits)
    log_free = multiply(matrix, -np.logaddexp(0., logits))
    survivors = p*np.exp(log_free)
    return -survivors.sum(), p*multiply(matrix, survivors) - (1-p)*survivors


def train(matrix, mapping, seed, steps, solver):
    n = matrix.shape[0]
    q = solver.width(n)
    # Zero signal gives p=1/(1+degree) for nonisolated vertices. Unlike the
    # fixed penalty relaxation, this does not start dense graphs at p=1/2.
    prior = -np.log(np.maximum(1., multiply(matrix, np.ones(n))))
    scale = 8.

    def loss(flat):
        theta = flat.reshape(4, q)
        logits = prior - scale*solver.scores(theta, mapping)
        value, gradient = objective(matrix, logits)
        return value, solver.score_gradient(theta, mapping, -scale*gradient).ravel()

    init = np.random.default_rng(seed+100000).uniform(-np.pi, np.pi, 4*q)
    fit = minimize(loss, init, jac=True, method='L-BFGS-B', options={'maxiter':steps,'maxcor':5})
    if not np.isfinite(fit.fun) or not np.all(np.isfinite(fit.x)):
        raise ArithmeticError(fit.message)
    return fit.x.reshape(4,q), dict(loss=float(fit.fun), iterations=int(fit.nit),
                                    status=str(fit.message), objective='survivors', scale=scale)
