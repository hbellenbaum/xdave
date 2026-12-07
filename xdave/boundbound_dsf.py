from .unit_conversions import J_TO_Ha, m_TO_ang, Ha_TO_J
from .plasma_state import PlasmaState
from .transit_matrix import scattering_matrix_bb, gaussian_lineshape

import numpy as np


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


class BoundBoundDSF:

    def __init__(self, state: PlasmaState) -> None:
        self.state = state

    def get_dsf_ground_state(self, n0, l0, m0, nf, k, w):
        w_atomic = w * J_TO_Ha
        k_atomic = k / m_TO_ang
        nlm_i = [n0, l0, m0]
        n_f = nf
        dsf = self._S_bb_i_ground_state(k=k_atomic, nlm_i=nlm_i, n_f=n_f)
        return dsf / Ha_TO_J

    def _S_bb_i_ground_state(w, k, nlm_i, n_f, z1=-1.0, z2=1.0, m1=1.0, m2=1836, n_max=4, sigma=1e-5):
        """
        Atomic units!
        """

        n_i, l_i, m_i = nlm_i
        kappa = kappa_pollock(m1, m2)
        z = Z_pollock(z1, z2, kappa)

        signal = np.zeros_like(w)
        w_0 = 0

        for l_f in range(0, n_f):
            for m_f in range(-l_f, l_f + 1):

                # Check if final state is identical to inital state and pass if so as this would constitute an elastic transition
                if (n_i == n_f) and (l_f == l_i) and (m_f == m_i):
                    continue

                transit = np.abs(scattering_matrix_bb(n_i, l_i, m_i, n_f, l_f, m_f, k, z)) ** 2
                w_0 = -kappa * z**2 / 4 * (1 / n_f**2 - 1 / n_i**2)

                lineshape = gaussian_lineshape(w, w_0, sigma)
                signal = signal + transit * lineshape

        return signal
