"""Fit occupation probabilities to population totals with fixed eligibility zeros."""

import numpy as np


def balance_occupations(
    original: np.ndarray, profile_mass: np.ndarray, allowed: np.ndarray,
) -> np.ndarray:
    """Preserve expected occupation totals by scaling rows and columns.

    The first axis identifies education profiles and the last identifies jobs.
    Intermediate axes distinguish age groups and sexes within each profile.
    """
    shape = original.shape
    original = original.reshape(-1, shape[-1])
    original = original / original.sum(axis=1, keepdims=True)
    mass = profile_mass.reshape(-1)
    target = mass @ original

    support = np.repeat(allowed, mass.size // len(allowed), axis=0)
    weights = np.where(support, original, 0)
    row_totals = weights.sum(axis=1, keepdims=True)
    if np.any(row_totals == 0):
        raise ValueError("An occupation profile has no eligible outcome with positive probability")
    weights /= row_totals

    active = mass > 0
    table = weights[active] * mass[active, None]
    row_target = mass[active, None]
    if np.any((target > 0) & (table.sum(axis=0) == 0)):
        raise ValueError("An occupation with a positive target has no eligible population")

    tolerance = 1e-10 * mass.sum()
    for _ in range(2000):
        column_totals = table.sum(axis=0)
        if np.max(np.abs(column_totals - target)) <= tolerance:
            weights[active] = table / row_target
            return weights.reshape(shape)
        table *= np.divide(target, column_totals, out=np.zeros_like(target), where=column_totals > 0)
        table *= row_target / table.sum(axis=1, keepdims=True)
    raise ValueError("Occupation targets did not converge under the education constraints")
