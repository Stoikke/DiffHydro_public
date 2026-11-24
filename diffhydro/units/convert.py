"""Field and dimension-level conversions between physical and code units."""

from __future__ import annotations

from typing import Any, Mapping
import jax.numpy as jnp

from .code_units import CodeUnits
from .field_dims import FIELD_DIMS
from .registry import Quantity, UnitParser


def _parser_dimension(dim: str) -> str:
    """Map code-scale aliases to the physical dimensions known by UnitParser."""
    return {
        "light_speed": "velocity",
        "radiation_energy_density": "energy_density",
    }.get(dim, dim)


def to_code(value: Any, dim: str, cu: CodeUnits, parser: UnitParser | None = None) -> Any:
    unit_parser = parser or UnitParser()
    if isinstance(value, str):
        if value.strip().lower().startswith("code:"):
            return float(value.split(":", 1)[1].strip())
        parsed = unit_parser.parse(value, expected_dim=_parser_dimension(dim))
        return parsed.cgs_value / cu.scale(dim)

    # jnp.asarray is a no-op on already-traced JAX arrays (safe under jit /
    # lax.while_loop) and also works on plain Python/NumPy scalars.
    return jnp.asarray(value)


def from_code(
    value: Any,
    dim: str,
    cu: CodeUnits,
    out_unit: str,
    parser: UnitParser | None = None,
) -> Quantity:
    unit_parser = parser or UnitParser()
    arr = jnp.asarray(value)

    if out_unit.strip().lower().startswith("code:"):
        unit = out_unit.split(":", 1)[1].strip() or "code"
        return Quantity(value=arr, unit=unit, dimension=dim)

    unit_factor = unit_parser.unit_factor_to_cgs(out_unit, expected_dim=_parser_dimension(dim))
    cgs_value = arr * cu.scale(dim)
    out = cgs_value / unit_factor
    return Quantity(value=out, unit=out_unit, dimension=dim)


def format_quantity(
    value: Any,
    dim: str,
    cu: CodeUnits,
    out_unit: str | None = None,
    parser: UnitParser | None = None,
) -> str:
    """Format a code-unit scalar or array for a human-facing diagnostic.

    ``radiation_energy_density`` is a display alias for the existing
    ``energy_density`` scale.  The conversion itself stays centralized in
    :func:`from_code`, so formatted values cannot use a different unit scale
    from machine-readable outputs.
    """
    aliases = {"radiation_energy_density": "energy_density"}
    dimension = aliases.get(dim, dim)
    unit_parser = parser or UnitParser()
    unit = out_unit or unit_parser.default_cgs_unit(dimension)
    quantity = from_code(value, dimension, cu, out_unit=unit, parser=unit_parser)
    return f"{quantity.value} {quantity.unit}"


def to_code_fields(
    fields: Mapping[str, Any],
    cu: CodeUnits,
    field_dims: Mapping[str, str] | None = None,
    parser: UnitParser | None = None,
) -> dict[str, Any]:
    dims = field_dims or FIELD_DIMS
    unit_parser = parser or UnitParser()
    out: dict[str, Any] = {}
    for name, value in fields.items():
        dim = dims.get(name)
        if dim is None:
            out[name] = value
            continue
        out[name] = to_code(value, dim, cu, parser=unit_parser)
    return out


def from_code_fields(
    fields: Mapping[str, Any],
    cu: CodeUnits,
    display_units: Mapping[str, str],
    field_dims: Mapping[str, str] | None = None,
    parser: UnitParser | None = None,
) -> dict[str, Quantity]:
    dims = field_dims or FIELD_DIMS
    unit_parser = parser or UnitParser()
    out: dict[str, Quantity] = {}
    for name, value in fields.items():
        dim = dims.get(name)
        if dim is None:
            continue
        out_unit = display_units.get(dim, unit_parser.default_cgs_unit(dim))
        out[name] = from_code(value, dim, cu, out_unit=out_unit, parser=unit_parser)
    return out


def temperature_from_Prho(p_code: Any, rho_code: Any, cu: CodeUnits) -> Any:
    """T [K] from pressure and density given in code units. Safe under jit."""
    p_arr = jnp.asarray(p_code)
    rho_arr = jnp.asarray(rho_code)
    # Work entirely with code-scaled quantities.  The algebra is equivalent
    # to the cgs expression but avoids overflowing/underflowing intermediate
    # pressure and density values in float32 configurations.
    return (p_arr / rho_arr) * cu.Temp_cgs


def temperature_code_from_Prho(p_code: Any, rho_code: Any, cu: CodeUnits) -> Any:
    """Compute temperature directly in code units from pressure and density,
    both given in code units. Equivalent to temperature_from_Prho(...) / cu.Temp_cgs,
    but avoids an unnecessary round-trip through cgs Kelvin. Safe under jit."""
    T_k = temperature_from_Prho(p_code, rho_code, cu)
    T_code = T_k / cu.Temp_cgs
    return T_code


def pressure_from_Trho(
    T: Any,
    rho_code: Any,
    cu: CodeUnits,
    parser: UnitParser | None = None,
) -> Any:
    unit_parser = parser or UnitParser()
    if isinstance(T, str):
        if T.strip().lower().startswith("code:"):
            t_code = float(T.split(":", 1)[1].strip())
            T_k = t_code * cu.Temp_cgs
        else:
            parsed = unit_parser.parse(T, expected_dim="temperature")
            T_k = parsed.cgs_value
    else:
        T_k = jnp.asarray(T)

    rho_arr = jnp.asarray(rho_code)
    return rho_arr * T_k / cu.Temp_cgs
