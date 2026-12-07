from orbitals import *

import numpy as np
from scipy.integrate import quad
from scipy.special import eval_genlaguerre, gammaln, genlaguerre, loggamma, factorial, spherical_jn
from sympy.physics.wigner import wigner_3j


def gaussian_lineshape(omega, omega_0, sig=1e-5):

    pref = 1 / (sig * np.sqrt(2 * np.pi))
    exp_fac = -1.0 / 2.0 * (omega - omega_0) ** 2 / sig**2

    return pref * np.exp(exp_fac)


def allowed_L(l, lp):
    Lmin = abs(l - lp)
    Lmax = l + lp
    L = np.arange(Lmin, Lmax + 1)
    return L[(l + lp + L) % 2 == 0]


def scattering_matrix_bb(n1, l1, m1, n2, l2, m2, q, Z):
    """
    Scattering matrix element for momentum transfer `q` between bound states (n1,l1,m1) and (n2,l2,m2)
    """

    # upper integration limit
    r_max = 100 * min(n1, n2) ** 2

    # return early if selection rules are violated
    if m1 != m2:
        return 0

    T = 0.0

    def integrant(r, L):
        return R_nl_bound(r, n1, l1, Z) * spherical_jn(L, q * r) * R_nl_bound(r, n2, l2, Z) * r**2

    for L in allowed_L(l1, l2):
        wig1 = wigner_3j(l1, L, l2, 0, 0, 0)
        wig2 = wigner_3j(l1, L, l2, -m1, 0, m2)

        A_m_L = (-1) ** m1 * np.sqrt((2 * l1 + 1) * (2 * l2 + 1)) * wig1 * wig2

        R_l_q = quad(integrant, 0.0, r_max, args=(L))[0]

        T = T + (2 * L + 1) * (1j) ** L * A_m_L * R_l_q

    return T


def scattering_matrix_bf(n1, l1, m1, ks, l2, m2, q, Z):
    """
    Scattering matrix element for momentum transfer `q` between bound (n1,l1,m1) and continuum state (k2,l2,m2)
    """

    T = np.zeros_like(ks, dtype=complex)

    if m1 != m2:
        return T

    def integrant(r, L, k):
        return R_nl_bound(r, n1, l1, Z) * R_kl_cont(r, k, l2, Z) * r**2 * spherical_jn(L, q * r)

    for L in allowed_L(l1, l2):
        wig1 = wigner_3j(l1, L, l2, 0, 0, 0)
        wig2 = wigner_3j(l1, L, l2, -m1, 0, m2)

        A_m_L = (-1) ** m1 * np.sqrt((2 * l1 + 1) * (2 * l2 + 1)) * wig1 * wig2

        R_L_M = np.vectorize(lambda k: quad(integrant, 0.0, 100.0 * n1**2, args=(L, k), complex_func=True)[0])(ks)

        T = T + (2 * L + 1) * (1j) ** L * A_m_L * R_L_M

    return T
