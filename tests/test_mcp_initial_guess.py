"""Regression test for the initial guess of the multi-component HNC solver.

MCPStaticStructureFactor.hnc_ab_ss started the iteration from c_s(r) = +beta*u_s(r), where u_s is the
short-range part of the Ng split. The one-component solvers start from c_s(r) = -beta*u_s(r), i.e.
c(r) = -beta*u(r), the large-r limit of HNC. With the plus sign the solver returns NaN for strongly coupled
Be (rho = 1.9 g/cc, Z = 2.4, Ti = 7.3 eV): at the best-fit parameters of the OMEGA example in the paper
(Sec. IV A, Te = 16.9 eV) and also at Te = Ti.
"""
import warnings

import numpy as np
import pytest
from xdave import ModelOptions, xDave
from xdave.plasma_state import get_fractions_from_Z

W = np.linspace(-300, 300, 21)  # W_R does not depend on the frequency grid
STRICT = dict(hnc_mix_fraction=0.5, hnc_delta=1e-10, hnc_max_iterations=200000)
SOLVER_FAILED = "The static structure factor solver has failed"


def rayleigh_weight(Te, Ti, **hnc):
    zmin, zmax, xmin, xmax = get_fractions_from_Z(2.4)  # Be2+ and Be3+
    kernel = xDave(
        mass_density=1.9,
        electron_temperature=Te,
        ion_temperature=Ti,
        elements=np.array(["Be", "Be"]),
        charge_states=np.array([zmin, zmax]),
        partial_densities=np.array([xmin, xmax]),
        models=ModelOptions(),
        **hnc,
    )
    out = kernel.run(w=W, angle=40, beam_energy=2960, mode="DYNAMIC")
    return float(np.atleast_1d(out[3])[0])


@pytest.mark.parametrize("Te", [16.9, 7.3], ids=["paper_best_fit", "te_equals_ti"])
@pytest.mark.parametrize("hnc", [{}, STRICT], ids=["xdave_defaults", "strict"])
def test_mcp_converges_for_strongly_coupled_be(Te, hnc):
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=SOLVER_FAILED)
        assert np.isfinite(rayleigh_weight(Te, 7.3, **hnc))


def test_rayleigh_weight_unchanged_where_old_start_converged():
    # Reference from 540c8fd (old start, STRICT): 1.4994089630; new start: 1.4994026555 (rel. 4.2e-6).
    assert rayleigh_weight(16.9, 16.9, **STRICT) == pytest.approx(1.499409, rel=1e-4)
