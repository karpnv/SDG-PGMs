# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

from examples.ru_person import RUPersonGenerator
from examples.ru_person.person_tables import read_tar

DATA = Path(__file__).parents[2] / "examples" / "ru_person" / "data" / "person_data.tar"


def test_ru_person_generates_adults_from_bundled_tables():
    samples = RUPersonGenerator().generate_samples(size=200, seed=0, disable_progress_bar=True)
    assert len(samples) == 200
    assert samples["age"].min() >= 18


def test_place_names_are_clean():
    tables = read_tar(DATA)
    county, city = tables["county_dist"].county.astype(str), tables["city_state_dist"].city.astype(str)
    assert {"Belgorod", "Nizhniy Novgorod"} <= set(county)
    for names in (county, city):
        assert not names.str.contains("Gorodskoy Okrug|Gorodskoe Naselenie|  ").any()
