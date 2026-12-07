import numpy as np
from mpmath import mp
from scipy.special import eval_genlaguerre, gammaln, genlaguerre, loggamma, factorial
from sympy.physics.wigner import wigner_3j

mp.dps = 40

hyp1f1 = np.frompyfunc(mp.hyp1f1, 3, 1)


def kappa_pollock(m1, m2):
    """
    Returns the kappa parameter as defined in Pollocks work in atomic units.
    """

    mu = m1 * m2 / (m1 + m2)
    return 1 / (2 * mu)


def Z_pollock(Z1, Z2, kappa):
    """
    Return Z parameter in atomic units as defined by Pollock.
    """

    return Z1 * Z2 / kappa


def C_nl_bound(n, l, Z):
    """
    Vectorized numerical stabilized version of the normalization constant.

    Important: there is a typo in the paper by Pollock, instead of (n+1)!, a factor of (n+l)! needs to appear in the denominator!

    """
    n = np.asarray(n, dtype=np.float64)
    l = np.asarray(l, dtype=np.float64)
    Z = np.asarray(Z, dtype=np.float64)

    if np.any(n <= 0):
        raise ValueError("All n values must be positive")
    if np.any(n - l - 1 < 0):
        raise ValueError("Require n - l - 1 >= 0 for all entries")

    log_val = (l + 1.5) * np.log(np.abs(Z) / n) + 0.5 * (gammaln(n - l) - np.log(2.0 * n) - gammaln(n + l + 1))

    return np.exp(log_val)


def R_nl_bound(r, n, l, Z):
    """

    Bound state radial wave function for system of effective charge.

    """

    norm_const_1 = C_nl_bound(n, l, Z)

    exp_fac = np.exp(-r * np.abs(Z) / (2 * n)) * r**l

    alpha = 2 * l + 1
    n_term = n - l - 1
    argument = r * np.abs(Z) / n

    lag_term = eval_genlaguerre(n_term, alpha, argument)

    R_nl = norm_const_1 * exp_fac * lag_term

    return R_nl


def C_cont_lk(l, k, Z):
    if k <= 0:
        raise ValueError("k must be positive")

    w = l + 1 + 1j * Z / (2.0 * k)

    logE = (
        0.5 * np.log(2.0 / np.pi) + np.log(k) - np.pi * Z / (4.0 * k) + np.real(loggamma(w)) - loggamma(2.0 * l + 2.0)
    )

    return np.exp(logE)


def R_kl_cont(r, k, l, Z):
    """
    Implementation of the continuum wave functions from Pollock.
    All in atomic units.
    """

    C_term = C_cont_lk(l, k, Z)

    exp_term = np.exp(-1j * k * r)

    pol_term = (2 * k * r) ** l

    a = l + 1 - 1j * Z / (2 * k)
    b = 2 * l + 2
    z = 2 * 1j * k * r

    hyp_term = complex(hyp1f1(a, b, 2j * k * r))

    r_nl = C_term * exp_term * pol_term * hyp_term

    return r_nl
