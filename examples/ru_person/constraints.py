"""Hard compatibility masks for Russian person data.

These are model constraints, not calibrated occupation probabilities. Applying
them to a sampler requires balancing occupation totals over eligible people.
"""
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import pandas as pd

EDUCATION_LEVELS = (
    "no_education", "primary", "basic_secondary", "general_secondary",
    "specialised_secondary_vocational", "bachelors", "graduate",
)
HIGHER_EDUCATION = frozenset({"bachelors", "graduate"})
MIN_AGE = 18
# Additional completion-age thresholds must be explicit model decisions.
EDUCATION_MIN_AGES = dict.fromkeys(EDUCATION_LEVELS, MIN_AGE)
EDUCATION_MIN_AGES.update(bachelors=20, graduate=22)

VOCATIONAL_OR_HIGHER = HIGHER_EDUCATION | {"specialised_secondary_vocational"}
SECONDARY_OR_HIGHER = VOCATIONAL_OR_HIGHER | {"general_secondary"}
ALL_EDUCATION = frozenset(EDUCATION_LEVELS)


@dataclass(frozen=True)
class OccupationRule:
    """Explicit synthetic-model requirements for an aggregate occupation.

    An optional field requirement applies to higher education only.
    For other levels, eligibility depends on the permitted education levels.
    """
    levels: frozenset[str]
    fields: frozenset[str] | None = None

    def rejection(self, level: str, field: str) -> str:
        if level not in self.levels:
            return "occupation.education_level"
        if level in HIGHER_EDUCATION and self.fields is not None and field not in self.fields:
            return "occupation.education_field"
        return ""


ENGINEERING = frozenset({"engineering_manufacturing_construction"})
SCIENCE_ENGINEERING = ENGINEERING | {"natural_sciences_mathematics", "agriculture_forestry_veterinary"}
ICT = ENGINEERING | {"ict", "natural_sciences_mathematics"}
BUSINESS = frozenset({"business_administration_law"})
LEGAL_SOCIAL_CULTURAL = BUSINESS | {"social_sciences_journalism", "arts_humanities"}
HEALTH = frozenset({"health_welfare"})
AGRICULTURE = frozenset({"agriculture_forestry_veterinary"})

# Every source subgroup has an explicit rule. Missing/new occupations are an
# error, never an implicit all-allowed row. These are dataset policy choices,
# not a claim that the coarse source categories establish legal qualifications.
OCCUPATION_RULES = {
    # Managers. Sector-specific management is too broad to restrict its field.
    "Chief executives, senior officials and legislators": OccupationRule(HIGHER_EDUCATION),
    "Administrative and commercial managers": OccupationRule(HIGHER_EDUCATION, BUSINESS),
    "Production and specialised services managers": OccupationRule(HIGHER_EDUCATION),
    "Hospitality, retail and other services managers": OccupationRule(VOCATIONAL_OR_HIGHER),
    # Professionals. Teaching covers different subjects, so its field is open.
    "Science and engineering professionals": OccupationRule(HIGHER_EDUCATION, SCIENCE_ENGINEERING),
    "Health professionals": OccupationRule(HIGHER_EDUCATION, HEALTH),
    "Teaching professionals": OccupationRule(HIGHER_EDUCATION),
    "Business and administration professionals": OccupationRule(HIGHER_EDUCATION, BUSINESS),
    "Information and communications technology professionals": OccupationRule(HIGHER_EDUCATION, ICT),
    "Legal, social and cultural professionals": OccupationRule(HIGHER_EDUCATION, LEGAL_SOCIAL_CULTURAL),
    # Associate professionals can qualify through vocational education.
    "Science and engineering associate professionals": OccupationRule(VOCATIONAL_OR_HIGHER, SCIENCE_ENGINEERING),
    "Health associate professionals": OccupationRule(VOCATIONAL_OR_HIGHER, HEALTH),
    "Business and administration associate professionals": OccupationRule(VOCATIONAL_OR_HIGHER, BUSINESS),
    "Information and communications technicians": OccupationRule(VOCATIONAL_OR_HIGHER, ICT),
    "Legal, social, cultural and related associate professionals": OccupationRule(VOCATIONAL_OR_HIGHER, LEGAL_SOCIAL_CULTURAL),
    # Clerical support: completed secondary education, without a field rule.
    "General and keyboard clerks": OccupationRule(SECONDARY_OR_HIGHER),
    "Customer services clerks": OccupationRule(SECONDARY_OR_HIGHER),
    "Numerical and material recording clerks": OccupationRule(SECONDARY_OR_HIGHER),
    "Other clerical support workers": OccupationRule(SECONDARY_OR_HIGHER),
    # Service groups combine different roles; apply an education-level floor.
    "Personal service workers": OccupationRule(SECONDARY_OR_HIGHER),
    "Sales workers": OccupationRule(SECONDARY_OR_HIGHER),
    "Personal care workers": OccupationRule(SECONDARY_OR_HIGHER),
    "Protective services workers": OccupationRule(SECONDARY_OR_HIGHER),
    # Skilled agriculture admits vocational or higher education.
    "Market-oriented skilled agricultural workers": OccupationRule(VOCATIONAL_OR_HIGHER, AGRICULTURE),
    "Market-oriented skilled forestry, fishery and hunting workers": OccupationRule(VOCATIONAL_OR_HIGHER, AGRICULTURE),
    "Subsistence farmers, fishers, hunters and gatherers": OccupationRule(ALL_EDUCATION),
    # Trades and stationary plant operations also admit general secondary education.
    "Building and related trades workers, excluding electricians": OccupationRule(SECONDARY_OR_HIGHER, ENGINEERING),
    "Metal, machinery and related trades workers": OccupationRule(SECONDARY_OR_HIGHER, ENGINEERING),
    "Handicraft and printing workers": OccupationRule(SECONDARY_OR_HIGHER, ENGINEERING | {"arts_humanities"}),
    "Electrical and electronic trades workers": OccupationRule(SECONDARY_OR_HIGHER, ENGINEERING | {"ict"}),
    "Food processing, wood working, garment and other craft and related trades workers": OccupationRule(
        SECONDARY_OR_HIGHER, ENGINEERING | {"agriculture_forestry_veterinary", "arts_humanities", "services"},
    ),
    "Stationary plant and machine operators": OccupationRule(SECONDARY_OR_HIGHER, ENGINEERING),
    "Assemblers": OccupationRule(SECONDARY_OR_HIGHER, ENGINEERING),
    # Driving licences are not recorded; this only checks general education.
    "Drivers and mobile plant operators": OccupationRule(SECONDARY_OR_HIGHER),
    # Explicitly no formal-education requirement for elementary occupations.
    "Cleaners and helpers": OccupationRule(ALL_EDUCATION),
    "Agricultural, forestry and fishery labourers": OccupationRule(ALL_EDUCATION),
    "Labourers in mining, construction, manufacturing and transport": OccupationRule(ALL_EDUCATION),
    "Food preparation assistants": OccupationRule(ALL_EDUCATION),
    "Street and related sales and service workers": OccupationRule(ALL_EDUCATION),
    "Refuse workers and other elementary workers": OccupationRule(ALL_EDUCATION),
    "not_in_workforce": OccupationRule(ALL_EDUCATION),
}
AGE_EDUCATION_KEY = "age_education_constraints"
OCCUPATION_EDUCATION_KEY = "occupation_education_constraints"


def age_education_mask(
    ages: Iterable[int],
    education_levels: Iterable[str] = EDUCATION_LEVELS,
    minimum_ages: Mapping[str, int] | None = None,
) -> pd.DataFrame:
    """One boolean entry for every age/level pair; no probability weights."""
    thresholds = EDUCATION_MIN_AGES if minimum_ages is None else minimum_ages
    education_levels = sorted(set(education_levels))
    rows = []
    for age in sorted(set(ages)):
        for level in education_levels:
            minimum = max(MIN_AGE, thresholds[level])
            allowed = age >= minimum
            rows.append((age, level, allowed, "" if allowed else "education.minimum_age"))
    return pd.DataFrame(rows, columns=["age", "education_level", "allowed", "rule_id"])


def occupation_education_mask(
    occupations: Iterable[str],
    fields: Iterable[str],
    education_levels: Iterable[str] = EDUCATION_LEVELS,
) -> pd.DataFrame:
    """Pair occupations with education profiles, including the field of study.

    Non-higher levels have an unknown field, represented by no_degree in the
    existing schema. Field requirements only apply to higher education.
    """
    fields = sorted(set(fields) - {"no_degree"})
    education_levels = sorted(set(education_levels))
    rows = []
    occupations = sorted(set(occupations))
    missing = set(occupations) - OCCUPATION_RULES.keys()
    if missing:
        raise ValueError(f"Missing education rules for occupations: {sorted(missing)}")
    for occupation in occupations:
        rule = OCCUPATION_RULES[occupation]
        for level in education_levels:
            for field in fields if level in HIGHER_EDUCATION else ["no_degree"]:
                reason = rule.rejection(level, field)
                rows.append((occupation, level, field, not reason, reason))
    return pd.DataFrame(rows, columns=[
        "occupation", "education_level", "bachelors_field", "allowed", "rule_id",
    ])


def constraint_tables(tables: Mapping[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Build masks from the actual category domains of an archive."""
    maximum_age = max(100, int(pd.to_numeric(tables["age_dist"].age).max()))
    levels = tables["education_dist"].education_level.unique()
    return {
        AGE_EDUCATION_KEY: age_education_mask(range(maximum_age + 1), levels),
        OCCUPATION_EDUCATION_KEY: occupation_education_mask(
            tables["detailed_occupation_dist"].detailed_occupation.unique(),
            tables["bachelors_dist"].bachelors_field.unique(), levels,
        ),
    }


def _validate_mask(samples: pd.DataFrame, mask: pd.DataFrame, keys: list[str]) -> None:
    checked = samples[keys].merge(mask, on=keys, how="left", validate="m:1")
    invalid = checked.allowed.isna() | checked.allowed.eq(False)
    if invalid.any():
        failures = checked.loc[invalid, keys + ["rule_id"]].head(5).fillna("unknown_combination")
        raise ValueError(f"Hard constraints violated ({' x '.join(keys)}): {failures.to_dict('records')}")


def validate_occupation(samples: pd.DataFrame, mask: pd.DataFrame) -> None:
    """Reject forbidden or unlisted occupation profiles."""
    _validate_mask(samples, mask, ["occupation", "education_level", "bachelors_field"])


def validate_samples(
    samples: pd.DataFrame,
    age_education: pd.DataFrame,
    occupation_education: pd.DataFrame,
) -> None:
    """Reject forbidden or unlisted combinations; never modify a sample."""
    _validate_mask(samples, age_education, ["age", "education_level"])
    validate_occupation(samples, occupation_education)
