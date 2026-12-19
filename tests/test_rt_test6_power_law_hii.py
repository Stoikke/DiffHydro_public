"""Full-grid regression for Iliev et al. (2009), radiation-hydro Test 6.

Run explicitly with ``DIFFHYDRO_RUN_FULL_ARTICLE_TESTS=1 pytest -q
 tests/test_rt_test6_power_law_hii.py``. The published 75 Myr run is
intentionally opt-in because it requires a large 3-D simulation.

The gas/source parameters and duration follow the paper. DiffHydro currently
uses a single photon group and a reduced light speed, rather than the
paper's frequency-dependent radiation treatment.
"""

import math
import os

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

import diffhydro as dh
from diffhydro.equationmanager_radiative_transf_no_chat_copy import (
    EquationManager as EquationManagerRT,
)
from diffhydro.physics import hydrogen_chemistry as hchem
from diffhydro.physics.fraction_xHII import HydrogenPhotoChemistryForce
from diffhydro.physics.radiative_transfer_fixed import StellarRadiationForce
from diffhydro.units import CodeUnits
from diffhydro.utils.diagnostics.stromgren import directional_radius_50


RUN_FULL_ARTICLE_TESTS = os.environ.get("DIFFHYDRO_RUN_FULL_ARTICLE_TESTS") == "1"
pytestmark = pytest.mark.skipif(
    not RUN_FULL_ARTICLE_TESTS,
    reason="Full 3-D article runs are opt-in; set DIFFHYDRO_RUN_FULL_ARTICLE_TESTS=1",
)

N = 128
GAMMA = 5.0 / 3.0
KPC_CGS = 3.0856775814913673e21
PC_CGS = KPC_CGS / 1000.0
MYR_CGS = 3.15576e13


class StateBlockFlux:
    def __init__(self, base_flux, state_slice):
        self.base_flux = base_flux
        self.state_slice = state_slice
        self.dx_o = base_flux.dx_o

    def flux(self, sol, ax, params, flux):
        local_flux = self.base_flux.flux(sol[self.state_slice], ax, params, flux)
        return jnp.zeros_like(sol).at[self.state_slice].set(local_flux)

    def timestep(self, sol):
        return self.base_flux.timestep(sol[self.state_slice])


def test_hii_region_crosses_core_into_inverse_square_envelope():
    """Test 6: n0=3.2 cm^-3, r0=91.5 pc, Q=1e50 s^-1, L=0.8 kpc."""
    central_density_cgs = 3.2
    core_radius_cgs = 91.5 * PC_CGS
    photon_rate_cgs = 1.0e50
    initial_temperature_K = 100.0
    box_cgs = 0.8 * KPC_CGS
    dx_cgs = box_cgs / N
    duration_cgs = 75.0 * MYR_CGS
    c_red_cgs = 2.0e-2 * hchem.C_LIGHT_CGS
    cell_mass_cgs = central_density_cgs * hchem.MH_CGS * dx_cgs**3

    units = CodeUnits.from_config(
        {
            "length": f"{dx_cgs} cm",
            "mass": f"{cell_mass_cgs} g",
            "velocity": f"{c_red_cgs} cm/s",
        },
        {"gamma": GAMMA, "mu": 1.0},
    )
    dx_code = 1.0
    light_speed_code = c_red_cgs / units.V_cgs
    dt_code = 0.1 / (3.0 * light_speed_code / dx_code)
    duration_code = duration_cgs / units.T_cgs
    max_steps = int(math.ceil(duration_code / dt_code)) + 10

    rt_eq = EquationManagerRT(
        light_speed=light_speed_code,
        mesh_shape=(N, N, N),
        eps=1e-30,
        passive_weighted=False,
        passive_advected=False,
    )
    hydro_eq = dh.EquationManager(
        gamma=GAMMA,
        n_cons=6,
        passive_names=("x_HII",),
        mesh_shape=(N, N, N),
        eps=1e-30,
    )
    rt_flux = StateBlockFlux(
        dh.ConvectiveFlux_Radiative_transfer(
            rt_eq,
            dh.HLL_Radiative_transfer_Local(rt_eq, dh.signal_speed_Rusanov),
            dh.PLM(limiter="VANLEER"),
            dx=dx_code,
        ),
        slice(0, rt_eq.n_cons),
    )
    hydro_flux = StateBlockFlux(
        dh.ConvectiveFlux(
            hydro_eq,
            dh.HLLC(hydro_eq, dh.signal_speed_Rusanov),
            dh.MUSCL3(limiter="MC"),
            dx=dx_code,
        ),
        slice(rt_eq.n_cons, rt_eq.n_cons + hydro_eq.n_cons),
    )
    stellar = StellarRadiationForce(
        dx=dx_code,
        injection_mode="stromgren",
        stromgren_rate=photon_rate_cgs * units.T_cgs,
        injection_geometry="radial_3D",
        gaussian_star=True,
        injection_momentum=False,
        eq=rt_eq,
        hydro_eq=hydro_eq,
        cu=units,
        chemistry=False,
    )
    chemistry = HydrogenPhotoChemistryForce(
        stellar,
        case="B",
        collisional=True,
        include_heating=True,
        include_cooling=True,
        mean_photon_energy_eV=20.0,
    )
    simulation = dh.hydro(
        n_super_step=max_steps,
        fluxes=[hydro_flux, rt_flux],
        forces=[stellar, chemistry],
        dx=dx_code,
        max_dt=dt_code,
        boundary=dh.OutflowBoundary,
        periodic_flux_divergence=False,
        use_mol=True,
    )

    coordinates = (np.arange(N, dtype=np.float64) - N // 2) * dx_cgs
    radius = np.sqrt(
        coordinates[:, None, None] ** 2
        + coordinates[None, :, None] ** 2
        + coordinates[None, None, :] ** 2
    )
    n_h_cgs = central_density_cgs * np.maximum(
        radius / core_radius_cgs, 1.0
    ) ** -2
    rho_code = n_h_cgs * hchem.MH_CGS / units.rho_cgs
    pressure_code = (
        n_h_cgs * hchem.KB_CGS * initial_temperature_K / units.P_cgs
    )
    state = jnp.zeros((10, N, N, N), dtype=jnp.float64)
    state = state.at[4].set(rho_code)
    state = state.at[8].set(pressure_code / (GAMMA - 1.0))
    params = {
        "star_masses": jnp.array([1.0]),
        "star_ages": jnp.array([0.0]),
        "star_metallicities": jnp.array([0.02]),
        "star_positions": jnp.array([[N // 2, N // 2, N // 2]], dtype=jnp.int32),
    }

    final_state, _, reached_time, _, steps = simulation.evolve_till_time(
        state,
        params,
        duration_code,
        max_steps=max_steps,
    )
    final_state = np.asarray(final_state)
    x_hii = np.asarray(chemistry.view.xHII(final_state), dtype=np.float64)
    radii = directional_radius_50(
        x_hii,
        dx_cgs,
        (N // 2, N // 2, N // 2),
    )

    assert int(steps) < max_steps
    assert float(reached_time) >= duration_code
    assert np.all(np.isfinite(final_state))
    assert np.all((x_hii >= 0.0) & (x_hii <= 1.0))
    assert x_hii[N // 2, N // 2, N // 2] > 0.5
    assert np.all(np.isfinite(radii))
    assert min(radii) > core_radius_cgs
