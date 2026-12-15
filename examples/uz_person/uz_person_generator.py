"""Uzbekistan person generator. Build the tables first:
    python -m uz_person.build_uz_person_data data uz_person/data/person_data.tar
Then: from uz_person.uz_person_generator import UZPersonGenerator
      samples = UZPersonGenerator().generate_samples(size=5, seed=0)
"""
from pathlib import Path

from person_generator_base import CountryPersonGenerator


class UZPersonGenerator(CountryPersonGenerator):
    COUNTRY = "Uzbekistan"
    DEFAULT_DATA_PATH = str(Path(__file__).parent / "data" / "person_data.tar")
