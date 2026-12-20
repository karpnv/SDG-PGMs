"""Hard age and education compatibility rules for Uzbekistan person data."""

from collections.abc import Iterable

import pandas as pd

MIN_AGE = 18
EDUCATION_MIN_AGES = {
    "no_education": MIN_AGE,
    "primary": MIN_AGE,
    "basic_secondary": MIN_AGE,
    "general_secondary": MIN_AGE,
    "specialised_secondary_vocational": MIN_AGE,
    "bachelors": 20,
    "graduate": 22,
}
AGE_EDUCATION_KEY = "age_education_constraints"


def age_education_mask(
    ages: Iterable[int],
    education_levels: Iterable[str] = EDUCATION_MIN_AGES,
) -> pd.DataFrame:
    """Build one compatibility entry for each age and education level."""
    levels = sorted(set(education_levels))
    rows = []
    for age in sorted(set(ages)):
        for level in levels:
            allowed = age >= EDUCATION_MIN_AGES[level]
            rows.append((age, level, allowed, "" if allowed else "education.minimum_age"))
    return pd.DataFrame(rows, columns=["age", "education_level", "allowed", "rule_id"])


def validate_samples(samples: pd.DataFrame, age_education: pd.DataFrame) -> None:
    """Reject forbidden or unlisted age and education pairs."""
    keys = ["age", "education_level"]
    checked = samples[keys].merge(age_education, on=keys, how="left", validate="m:1")
    invalid = checked["allowed"].isna() | checked["allowed"].eq(False)
    if invalid.any():
        failures = checked.loc[invalid, keys + ["rule_id"]].head(5).fillna("unknown_combination")
        raise ValueError(f"Hard constraints violated ({' x '.join(keys)}): {failures.to_dict('records')}")
