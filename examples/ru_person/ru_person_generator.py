"""Russia person generator. Build the tables first:
    python -m ru_person.build_ru_person_data data ru_person/data/person_data.tar
Then: from ru_person.ru_person_generator import RUPersonGenerator
      samples = RUPersonGenerator().generate_samples(size=5, seed=0)
"""
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import logging
import random
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import IO

import numpy as np
import pandas as pd
from pgmpy import config
from pgmpy.factors.discrete import TabularCPD

from pgms.generators.base.pgm_generator import Edge, PGMGenerator
from pgms.generators.base.utils import tensor_normalize

from . import constraints
from .data import RUPersonData
from .occupation_balance import balance_occupations
from us_person import age_utils

from .person_generator_base import CountryPersonGenerator
from .person_tables import read_tar

# Set up logging
logging.basicConfig()
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

USPersonDataPath = str | IO

DEFAULT_PERSON_DATA_FILENAME = "person_data.tar"
DEFAULT_PERSON_DATA_PRIMARY_PATH = str(
    Path(__file__).parent / "data" / DEFAULT_PERSON_DATA_FILENAME
)

class RUPersonGenerator(CountryPersonGenerator):
    COUNTRY = "Russia"

    def __init__(
        self,
        data_path: USPersonDataPath | None = None,
        data: RUPersonData | None = None,
    ):
        if data_path is not None and data is not None:
            raise ValueError("Only one of data_path or data should be provided.")
        if (data is None) and (data_path is None):
            data_path = DEFAULT_PERSON_DATA_PRIMARY_PATH
        super().__init__(data_path=data_path, data=data)

    def get_variables(self, data: RUPersonData) -> dict[str, list[str]]:
        return {
            "zipcode": list(data.total_dist["zipcode"].cat.categories),
            "zip_prefix4": list(data.total_dist["zip_prefix4"].cat.categories),
            "sex": list(data.age_sex_dist["sex"].cat.categories),
            "age": list(data.age_dist["age"].cat.categories),
            "age_group": list(data.age_sex_dist["age_group"].cat.categories),
            "age_group_marital": list(
                data.age_group_map["age_group_marital"].cat.categories
            ),
            "age_group_education": list(
                data.age_group_map["age_group_education"].cat.categories
            ),
            "age_group_bachelors": list(
                data.age_group_map["age_group_bachelors"].cat.categories
            ),
            "age_group_occupation": list(
                data.age_group_map["age_group_occupation"].cat.categories
            ),
            "marital_status": list(data.marital_dist["marital_status"].cat.categories),
            "education_level": list(
                data.education_dist["education_level"].cat.categories
            ),
            "education_level_bachelors": list(
                data.occupation_dist["education_level_bachelors"].cat.categories
            ),
            "bachelors_field": list(
                data.bachelors_dist["bachelors_field"].cat.categories
            ),
            "occupation": list(data.occupation_dist["occupation"].cat.categories),
            "detailed_occupation": list(
                data.detailed_occupation_dist["detailed_occupation"].cat.categories
            ),
            "race_group": list(data.race_dist["race_group"].cat.categories),
            "last_name": list(data.last_name_dist.index.categories),
            "first_name": list(data.first_name_dist.index.categories),
            "middle_name": list(data.middle_name_dist.index.categories),
            "city": list(data.city_state_dist["city"].cat.categories),
            "state": list(data.city_state_dist["state"].cat.categories),
            # Not a PGM node; declared so that `country` can be passed via
            # `generate_samples(evidence=...)` for symmetry with city/state
            # (both are also derived in post-processing).
            "country": [self.COUNTRY],
        }

    def get_latents(self) -> list[str]:
        # Define latent/unobserved variables
        # These will be treated like any other variable,
        # except that they are removed from the final samples
        return [
            "zip_prefix4",
            "age_group",
            "age_group_education",
            "age_group_bachelors",
            "age_group_marital",
            "age_group_occupation",
            "education_level_bachelors",
            "race_group",
        ]

    def get_data(
        self,
        data_path: USPersonDataPath | None = None,
        data: RUPersonData | None = None,
    ) -> RUPersonData:
        """Load count tables from a tarfile containing parquet pandas dataframes."""
        if data is None:
            data = RUPersonData(**read_tar(data_path))
        # Existing archives contain a constant US-schema column, not source data.
        data.race_dist = data.race_dist.drop(columns=["race_broad"], errors="ignore")
        # Parquet can't handle columns as categoricals; needs to be done on load.
        data.last_name_dist.columns = data.last_name_dist.columns.astype("category")
        # Similarly for ints
        data.age_dist.age = data.age_dist.age.astype("category")
        return data

    def get_edges(self, *args, **kwargs) -> list[list[Edge]]:
        return [
            [
                Edge(start="zipcode", end="sex"),
                Edge(start="zipcode", end="age_group"),
                Edge(start="sex", end="age_group"),
                Edge(start="age_group", end="age"),
                Edge(start="sex", end="age"),
            ],
            [
                Edge(start="zipcode", end="marital_status"),
                Edge(start="sex", end="marital_status"),
                Edge(start="age_group_marital", end="marital_status"),
                Edge(start="zipcode", end="education_level"),
                Edge(start="sex", end="education_level"),
                Edge(start="age_group_education", end="education_level"),
                Edge(start="zipcode", end="bachelors_field"),
                Edge(start="sex", end="bachelors_field"),
                Edge(start="age_group_bachelors", end="bachelors_field"),
                Edge(start="zip_prefix4", end="race_group"),
            ],
            [
                Edge(start="age_group_occupation", end="occupation"),
                Edge(start="education_level_bachelors", end="occupation"),
                Edge(start="sex", end="occupation"),
                Edge(start="occupation", end="detailed_occupation"),
                Edge(start="education_level_bachelors", end="detailed_occupation"),
                Edge(start="age_group_occupation", end="detailed_occupation"),
                Edge(start="sex", end="detailed_occupation"),
                Edge(start="race_group", end="last_name"),
                Edge(start="race_group", end="first_name"),
                Edge(start="sex", end="first_name"),
                Edge(start="race_group", end="middle_name"),
                Edge(start="sex", end="middle_name"),
            ],
        ]

    def get_mappings(self, data: RUPersonData) -> dict[str, pd.DataFrame]:
        """Load deterministic mappings for use in postprocessing."""
        county_dist = (
            data.county_dist.groupby("zipcode", observed=True)["county"]
            .apply(list)
            .reset_index()
        )
        masks = constraints.constraint_tables({
            key: getattr(data, key) for key in (
                "age_dist", "education_dist", "detailed_occupation_dist", "bachelors_dist",
            )
        })
        for key in masks:
            archived = getattr(data, key)
            if archived is not None:
                masks[key] = archived
        return {
            **masks,
            "city_state_zip": data.city_state_dist[["zipcode", "city", "state"]],
            "county_zip": county_dist,
            "age_group": data.age_group_map,
        }

    def validate_samples(self, samples: pd.DataFrame) -> None:
        """Check both hard masks without modifying samples."""
        constraints.validate_samples(
            samples,
            self.mappings[constraints.AGE_EDUCATION_KEY],
            self.mappings[constraints.OCCUPATION_EDUCATION_KEY],
        )

    def _occupation_profile_mass(self, age_group_map, zipcode, sex, age_group, education, bachelors):
        """Marginalize the upstream CPDs over zipcode and source age group."""
        age_map = age_group_map.set_index("age_group").loc[self.variables["age_group"]]
        education_age = [self.variables["age_group_education"].index(age)
                         for age in age_map.age_group_education]
        bachelors_age = [self.variables["age_group_bachelors"].index(age)
                         for age in age_map.age_group_bachelors]
        zip_sex_age = np.einsum("z,sz,azs->zsa", zipcode.values.cpu().numpy(),
                               sex.values.cpu().numpy(), age_group.values.cpu().numpy(), dtype=np.float64)
        education_probs = education.values.cpu().numpy()[:, :, education_age, :]
        field_probs = bachelors.values.cpu().numpy()[:, :, :, bachelors_age]
        education_mass = np.einsum("zsa,ezas->eas", zip_sex_age, education_probs)
        degree_mass = np.einsum("zsa,ezas,fzsa->efas", zip_sex_age, education_probs, field_probs)

        profiles = self.variables["education_level_bachelors"]
        mass = np.zeros((len(profiles), len(self.variables["age_group_occupation"]), len(self.variables["sex"])))
        for age_index, age in enumerate(age_map.age_group_occupation):
            target_age = self.variables["age_group_occupation"].index(age)
            for profile_index, profile in enumerate(profiles):
                level, _, field = profile.partition("-")
                e = self.variables["education_level"].index(level)
                if field:
                    f = self.variables["bachelors_field"].index(field)
                    mass[profile_index, target_age] += degree_mass[e, f, age_index]
                else:
                    mass[profile_index, target_age] += education_mass[e, age_index]
        return mass

    def _balanced_occupation_cpds(self, major_cpd, detailed_cpd, profile_mass):
        profile_vars = ["education_level_bachelors", "age_group_occupation", "sex"]
        profiles, ages, _ = (self.variables[key] for key in profile_vars)
        jobs = self.variables["detailed_occupation"]
        inactive = jobs.index("not_in_workforce")
        mask = self.mappings[constraints.OCCUPATION_EDUCATION_KEY]
        allowed = mask.pivot(index=["education_level", "bachelors_field"],
                             columns="occupation", values="allowed")
        profile_keys = [
            (level, field if sep else "no_degree")
            for level, sep, field in (profile.partition("-") for profile in profiles)
        ]
        allowed = allowed.reindex(index=profile_keys, columns=jobs, fill_value=False).fillna(False)
        major = major_cpd.values.cpu().numpy().astype(np.float64)
        detailed = detailed_cpd.values.cpu().numpy().astype(np.float64)
        # Keep the original joint probabilities as preferences during balancing.
        joint = np.einsum("mea,dms->easmd", major, detailed)
        if "85_plus" in ages:
            older = ages.index("85_plus")
            joint[:, older] = 0
            major_inactive = self.variables["occupation"].index("not_in_workforce")
            joint[:, older, :, major_inactive, inactive] = 1

        original = joint.sum(axis=-2)
        probabilities = balance_occupations(original, profile_mass, allowed.to_numpy(dtype=bool))
        # Recover the original split across major groups for each detailed job.
        split = np.divide(joint, original[..., None, :], out=np.zeros_like(joint),
                          where=original[..., None, :] > 0)
        joint = split * probabilities[..., None, :]
        major = joint.sum(axis=-1)
        detailed = np.divide(joint, major[..., None], out=np.zeros_like(joint),
                             where=major[..., None] > 0)
        # A caller may fix a major group with zero conditional probability.
        detailed[..., inactive] += major == 0

        def cpd(variable, parents, values):
            return TabularCPD(
                variable=variable,
                variable_card=len(self.variables[variable]),
                values=values.reshape(len(self.variables[variable]), -1),
                evidence=parents,
                evidence_card=[len(self.variables[parent]) for parent in parents],
                state_names={key: self.variables[key] for key in [variable, *parents]},
            )

        return (
            cpd("occupation", profile_vars, np.moveaxis(major, -1, 0)),
            cpd("detailed_occupation", [*profile_vars, "occupation"], np.moveaxis(detailed, -1, 0)),
        )

    def get_cpds(self, data: RUPersonData) -> list[dict[str, TabularCPD]]:
        """Create CPDs based on count tables or defaults."""

        logger.info("Building PGM statistics...")

        # Top-level CPDs
        vals = data.total_dist.sort_values("zipcode")["count"].values[:, None]
        zipcode_cpd = TabularCPD(
            variable="zipcode",
            variable_card=len(self.variables["zipcode"]),
            values=tensor_normalize(
                vals,
                config.get_dtype(),
                config.get_device(),
            ),
            state_names={"zipcode": list(self.variables["zipcode"])},
        )

        # Calculate sex probabilities
        sex_probs = (
            data.age_sex_dist.groupby(["zipcode", "sex"], observed=True)["count"]
            .sum()
            .reset_index()
        )
        sex_cpd = self.fill_na_and_gen_cpd(sex_probs, "sex", ["zipcode"])

        # Calculate age group probabilities
        age_group_cpd = self.fill_na_and_gen_cpd(
            data.age_sex_dist,
            "age_group",
            ["zipcode", "sex"],
        )

        # Calculate age probabilities
        age_cpd = self.fill_na_and_gen_cpd(
            data.age_dist,
            "age",
            ["age_group", "sex"],
        )

        # Calculate marital status probabilities
        marital_evidence = ["zipcode", "sex", "age_group_marital"]
        marital_cpd = self.fill_na_and_gen_cpd(
            data.marital_dist, "marital_status", marital_evidence
        )

        # Calculate education level probabilities
        education_evidence = ["zipcode", "age_group_education", "sex"]
        education_cpd = self.fill_na_and_gen_cpd(
            data.education_dist, "education_level", education_evidence
        )

        # Calculate bachelors probabilities
        bachelors_evidence = ["zipcode", "sex", "age_group_bachelors"]
        bachelors_cpd = self.fill_na_and_gen_cpd(
            data.bachelors_dist, "bachelors_field", bachelors_evidence
        )

        # Calculate occupation probabilities
        occupation_evidence = [
            "education_level_bachelors",
            "age_group_occupation",
        ]
        occupation_cpd = self.fill_na_and_gen_cpd(
            data.occupation_dist, "occupation", occupation_evidence
        )

        # Calculate detailed occupation probabilities. pseudocount=0 is
        # intentional: detailed occupations are only meaningful within their
        # parent occupation group, so a uniform Laplace prior would put mass
        # on (occupation, detailed_occupation) pairs that should be impossible.
        detailed_occupation_evidence = ["occupation", "sex"]
        detailed_occupation_cpd = self.fill_na_and_gen_cpd(
            data.detailed_occupation_dist,
            "detailed_occupation",
            detailed_occupation_evidence,
            pseudocount=0,
        )

        profile_mass = self._occupation_profile_mass(
            data.age_group_map, zipcode_cpd, sex_cpd, age_group_cpd, education_cpd, bachelors_cpd,
        )
        occupation_cpd, detailed_occupation_cpd = self._balanced_occupation_cpds(
            occupation_cpd, detailed_occupation_cpd, profile_mass,
        )

        # Nationality by region, directly from the Rosstat count table.
        race_group_cpd = self.fill_na_and_gen_cpd(
            data.race_dist, "race_group", ["zip_prefix4"]
        )

        last_name_cpd = TabularCPD(
            variable="last_name",
            variable_card=len(self.variables["last_name"]),
            values=tensor_normalize(
                data.last_name_dist.values, config.get_dtype(), config.get_device()
            ),
            evidence=["race_group"],
            evidence_card=[len(self.variables[k]) for k in ["race_group"]],
            state_names={
                k: list(self.variables[k]) for k in ["race_group", "last_name"]
            },
        )

        first_name_cpd = TabularCPD(
            variable="first_name",
            variable_card=len(self.variables["first_name"]),
            values=tensor_normalize(
                data.first_name_dist.values,
                config.get_dtype(),
                config.get_device(),
            ),
            evidence=["race_group", "sex"],
            evidence_card=[
                len(self.variables[k]) for k in ["race_group", "sex"]
            ],
            state_names={
                k: list(self.variables[k])
                for k in ["race_group", "sex", "first_name"]
            },
        )

        middle_name_cpd = TabularCPD(
            variable="middle_name",
            variable_card=len(self.variables["middle_name"]),
            values=tensor_normalize(
                data.middle_name_dist.values,
                config.get_dtype(),
                config.get_device(),
            ),
            evidence=["race_group", "sex"],
            evidence_card=[
                len(self.variables[k]) for k in ["race_group", "sex"]
            ],
            state_names={
                k: list(self.variables[k])
                for k in ["race_group", "sex", "middle_name"]
            },
        )

        cpd_definitions = [
            {
                "zipcode": zipcode_cpd,
                "sex": sex_cpd,
                "age_group": age_group_cpd,
                "age": age_cpd,
            },
            {
                "marital_status": marital_cpd,
                "education_level": education_cpd,
                "bachelors_field": bachelors_cpd,
                "race_group": race_group_cpd,
            },
            {
                "occupation": occupation_cpd,
                "detailed_occupation": detailed_occupation_cpd,
                "last_name": last_name_cpd,
                "first_name": first_name_cpd,
                "middle_name": middle_name_cpd,
            },
        ]
        return cpd_definitions

    def generate_zipcode_groups(self, samples: pd.DataFrame) -> pd.DataFrame:
        """
        Generate 4-digit region prefixes.
        """
        samples["zip_prefix4"] = samples["zipcode"].str[:4]
        return samples

    def generate_education_bachelors_field(self, samples: pd.DataFrame) -> pd.DataFrame:
        """
        Combine education_level and bachelors_field into a single column.
        """
        samples["education_level_bachelors"] = samples["education_level"]
        condition = samples["education_level"].isin(["bachelors", "graduate"])
        samples.loc[condition, "education_level_bachelors"] = (
            samples.loc[condition, "education_level"]
            + "-"
            + samples.loc[condition, "bachelors_field"]
        )
        return samples

    def set_pre_college_bachelors_to_na(self, samples: pd.DataFrame) -> pd.DataFrame:
        """
        Zero out bachelor's field for education below bachelor's.
        """
        mask_below_bachelors = ~samples["education_level"].isin(
            ["bachelors", "graduate"]
        )
        samples.loc[mask_below_bachelors, "bachelors_field"] = "no_degree"
        return samples

    def postprocess_occupation(self, samples: pd.DataFrame) -> pd.DataFrame:
        """
        Change occupation to detailed occupation and set to
        'not_in_workforce' for individuals over 85.

        Args:
            samples: DataFrame containing occupation column

        Returns:
            DataFrame with modified occupation values
        """

        samples["occupation"] = samples["detailed_occupation"]
        samples = samples.drop(columns=["detailed_occupation"])
        samples.loc[samples["age_group"] == "85_plus", "occupation"] = (
            "not_in_workforce"
        )

        constraints.validate_occupation(samples, self.mappings[constraints.OCCUPATION_EDUCATION_KEY])
        return samples

    def append_city_state_country(self, samples: pd.DataFrame) -> pd.DataFrame:
        """
        Append the city and state based on zipcode.
        Country is set to "Russia".

        Args:
            samples: DataFrame containing generated records

        Returns:
            DataFrame with additional city and state columns
        """
        samples = pd.merge(
            samples,
            self.mappings["city_state_zip"],
            how="left",
            left_on="zipcode",
            right_on="zipcode",
            validate="m:1",
        )
        samples["city"] = samples["city"].astype(str)
        samples["state"] = samples["state"].astype(str)
        samples["country"] = self.COUNTRY
        return samples

    def append_county(self, samples: pd.DataFrame) -> pd.DataFrame:
        """
        Append the county based on zipcode.
        Requires sampling one of the counties mapped to the zipcode.

        Args:
            samples: DataFrame containing generated records

        Returns:
            DataFrame with additional county column
        """
        samples = pd.merge(
            samples,
            self.mappings["county_zip"],
            how="left",
            left_on="zipcode",
            right_on="zipcode",
        )
        samples["county"] = samples["county"].apply(lambda x: random.choice(x))
        samples["county"] = samples["county"].astype(str)
        return samples

    def append_age_groups(self, samples: pd.DataFrame) -> pd.DataFrame:
        """
        Append the different granularities of age groups.

        Args:
            samples: DataFrame containing generated records

        Returns:
            DataFrame with additional age_group columns
        """
        samples = pd.merge(
            samples,
            self.mappings["age_group"],
            how="left",
            left_on="age_group",
            right_on="age_group",
            validate="m:1",
        )
        return samples

    def add_birth_date(self, samples: pd.DataFrame) -> pd.DataFrame:
        """
        Add a birth date based on the age column.
        """
        samples["birth_date"] = samples["age"].apply(
            age_utils.convert_age_to_birth_date
        )
        return samples

    def add_uuid(self, samples: pd.DataFrame) -> pd.DataFrame:
        """
        Add a unique UUID to each record in the DataFrame.

        Args:
            samples: DataFrame containing generated records

        Returns:
            DataFrame with additional uuid column
        """

        # Generate UUIDs
        samples["uuid"] = [str(uuid.uuid4()) for _ in range(len(samples))]

        return samples

    def get_postprocessing_steps(self) -> list[list[Callable]]:
        """Load postprocessing steps for all models."""
        return [
            [
                self.generate_zipcode_groups,
                self.append_age_groups,
            ],
            [
                self.set_pre_college_bachelors_to_na,
                self.generate_education_bachelors_field,
            ],
            [
                self.convert_names_to_titlecase,
                self.append_city_state_country,
                self.append_county,
                self.postprocess_occupation,
                self.add_birth_date,
                self.add_uuid,
                self.feminize_surnames,
            ],
        ]
