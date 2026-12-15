"""Russia person generator. Build the tables first:
    python -m ru_person.build_ru_person_data data ru_person/data/person_data.tar
Then: from ru_person.ru_person_generator import RUPersonGenerator
      samples = RUPersonGenerator().generate_samples(size=5, seed=0)
"""
from pathlib import Path

from person_generator_base import CountryPersonGenerator


class RUPersonGenerator(CountryPersonGenerator):
    COUNTRY = "Russia"
    DEFAULT_DATA_PATH = str(Path(__file__).parent / "data" / "person_data.tar")
