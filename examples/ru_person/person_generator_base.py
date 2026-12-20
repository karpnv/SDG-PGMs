"""Shared base for country person generators: the us_person graph and CPDs, minus US-only post-processing.

Needs SDG-PGMs installed and the us_person example importable (as in Kolya's locale_plan notebook).
Country subclasses: uz_person.uz_person_generator.UZPersonGenerator, ru_person.ru_person_generator.RUPersonGenerator
"""
from pgms.generators.base.pgm_generator import PGMGenerator

from .person_tables import feminine_surname

US_ONLY_STEPS = {"generate_phone_number", "generate_email_address", "generate_us_national_id"}


class CountryPersonGenerator(PGMGenerator):
    COUNTRY = ""
    DEFAULT_DATA_PATH = ""

    def __init__(self, data_path=None, data=None):
        super().__init__(data_path=None if data is not None else (data_path or self.DEFAULT_DATA_PATH), data=data)

    def get_variables(self, data):
        variables = super().get_variables(data)
        variables["country"] = [self.COUNTRY]
        return variables

    def convert_names_to_titlecase(self, samples):
        # names are stored in proper case; str.title() would capitalise "oʻgʻli" / "qizi"
        return samples

    def append_city_state_country(self, samples):
        samples = super().append_city_state_country(samples)
        samples["country"] = self.COUNTRY
        return samples

    def feminize_surnames(self, samples):
        female = samples["sex"] == "Female"
        samples.loc[female, "last_name"] = samples.loc[female, "last_name"].map(feminine_surname)
        return samples

    def get_postprocessing_steps(self):
        steps = super().get_postprocessing_steps()
        steps[-1] = [f for f in steps[-1] if f.__name__ not in US_ONLY_STEPS] + [self.feminize_surnames]
        return steps
