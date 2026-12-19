# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

from examples.uz_person import UZPersonGenerator
from examples.uz_person.person_tables import read_tar

DATA = Path(__file__).parents[2] / "examples" / "uz_person" / "data" / "person_data.tar"


def test_uz_person_generates_adults_from_bundled_tables():
    samples = UZPersonGenerator().generate_samples(size=200, seed=0, disable_progress_bar=True)
    assert len(samples) == 200
    assert samples["age"].min() >= 18


def test_education_differs_by_region_as_in_the_census():
    edu = read_tar(DATA)["education_dist"]
    region = edu.zipcode.astype(str).str[:4]
    higher = edu.education_level.isin(["bachelors", "graduate"])
    share = edu[higher].groupby(region)["count"].sum() / edu.groupby(region)["count"].sum()
    assert share["1726"] > 2 * share["1703"]  # Tashkent city vs Andijan region
