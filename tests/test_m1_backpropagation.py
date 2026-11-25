import jax
import jax.numpy as jnp
import numpy as np
import pytest

from diffhydro.equationmanager_radiative_transf_no_chat import (
    EquationManager as LegacyRTEquationManager,
)
from diffhydro.equationmanager_radiative_transf_no_chat_copy import (
    EquationManager as RTEquationManager,
)
from diffhydro.physics.hydrogen_chemistry import limit_m1_flux_cone
from diffhydro.solver.recon import PLM


jax.config.update("jax_enable_x64", True)


@pytest.mark.parametrize(
    "equation_manager_type",
    [LegacyRTEquationManager, RTEquationManager],
    ids=["production-import", "RT-validation-import"],
)
def test_m1_flux_gradient_is_finite_at_zero_flux(equation_manager_type):
    eq = equation_manager_type(light_speed=1.0, mesh_shape=(2, 2, 2), eps=1e-20)
    state = jnp.zeros((4, 2, 2, 2), dtype=jnp.float64).at[0].set(1.0)

    def summed_flux(fx):
        conservatives = state.at[1].set(fx)
        primitives = eq.get_primitives_from_conservatives(conservatives)
        return jnp.sum(eq.get_fluxes_xi(primitives, conservatives, axis=0))

    gradient = jax.jit(jax.grad(summed_flux))(state[1])

    assert jnp.all(jnp.isfinite(gradient))
    np.testing.assert_allclose(gradient, jnp.ones_like(gradient), rtol=1e-10, atol=1e-10)

    perturbation = 1e-6
    direction = jnp.ones_like(state[1])
    finite_difference = (
        summed_flux(perturbation * direction)
        - summed_flux(-perturbation * direction)
    ) / (2.0 * perturbation)
    np.testing.assert_allclose(
        float(jnp.sum(gradient)), float(finite_difference), rtol=1e-8, atol=1e-8
    )


def test_plm_gradient_is_finite_for_constant_cells():
    reconstruction = PLM(limiter="VANLEER")

    def reconstructed_loss(values):
        face = reconstruction.reconstruct_xi(values, axis=0, j=0)
        return jnp.sum(face * face)

    values = jnp.ones((4, 3, 2), dtype=jnp.float64)
    gradient = jax.jit(jax.grad(reconstructed_loss))(values)

    assert jnp.all(jnp.isfinite(gradient))
    np.testing.assert_allclose(
        gradient, 2.0 * jnp.ones_like(values), rtol=1e-10, atol=1e-10
    )


def test_chemistry_m1_cone_gradient_is_finite_at_zero_flux():
    def limited_flux(fx):
        limited = limit_m1_flux_cone(
            jnp.ones_like(fx), fx, jnp.zeros_like(fx), jnp.zeros_like(fx),
            c=1.0, eps=1e-20,
        )
        return jnp.sum(limited[0])

    flux = jnp.zeros((2, 2, 2), dtype=jnp.float64)
    gradient = jax.jit(jax.grad(limited_flux))(flux)

    assert jnp.all(jnp.isfinite(gradient))
    np.testing.assert_allclose(gradient, jnp.ones_like(gradient), rtol=1e-10, atol=1e-10)
