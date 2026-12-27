"""Пример запуска: python ru_plan.py -Ru -model=deepseek-v4-flash-0731"""

import argparse
import ast
import json
import os
import sys
from getpass import getpass
from pathlib import Path
from unittest.mock import patch

import data_designer.config as dd
import numpy as np
import pandas as pd
import requests
from data_designer.engine.dataset_builders import dataset_builder
from data_designer.interface import DataDesigner
from dotenv import load_dotenv
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent
PGMS_ROOT = ROOT.parents[1]
WORKSPACE = PGMS_ROOT.parent
DATA = ROOT / "data"
NEW_SAMPLES_FLAG = False
USE_CUSTOM_PROVIDER = True

TRAITS = [
    "openness",
    "conscientiousness",
    "extraversion",
    "agreeableness",
    "neuroticism",
]
BIG_FIVE_LABELS_RU = ("очень низкий", "низкий", "средний", "высокий", "очень высокий")
BIG_FIVE_LABELS_EN = ("very low", "low", "average", "high", "very high")


BIG_FIVE_DESCRIPTIONS_RU = {
    "openness": (
        "Явно предпочитает привычный распорядок и знакомую обстановку. Придерживается традиционных взглядов и ценит практичность выше абстрактных идей.",
        "Обычно предпочитает порядок и предсказуемость. Склонен к практическому подходу и сосредоточен на текущих задачах.",
        "Сочетает любознательность с практичностью. Ценит и новые идеи, и проверенные методы.",
        "Проявляет любознательность, ценит искусство, новые идеи и разнообразный опыт. Открыт к нестандартным подходам.",
        "Обладает богатым воображением и выраженной интеллектуальной любознательностью. Особенно интересуется новым, искусством и абстрактными идеями.",
    ),
    "conscientiousness": (
        "Действует спонтанно, легко меняет планы и часто избегает строгих рамок. Может испытывать трудности с организацией дел и соблюдением сроков.",
        "Часто относится к обязательствам без особого напряжения и бывает неорганизован. Ценит гибкость выше строгого планирования.",
        "Сочетает организованность с гибкостью. Достаточно надёжен и внимательно относится к своим обязанностям.",
        "Организован, надёжен и методичен. Планирует заранее и выполняет взятые обязательства.",
        "Отличается исключительной организованностью и дисциплиной. Стремится к результатам и соблюдению высоких стандартов.",
    ),
    "extraversion": (
        "Явно предпочитает уединение и спокойную обстановку. Общение может быстро утомлять.",
        "Обычно сдержан и комфортно чувствует себя в одиночестве. Предпочитает небольшие компании многолюдным встречам.",
        "Сочетает общение с потребностью побыть наедине с собой. В компании в меру разговорчив.",
        "Общителен, открыт и энергичен. Любит проводить время с другими людьми и участвовать в групповых занятиях.",
        "Очень общителен и заряжается энергией от общения с людьми. Много говорит и комфортно чувствует себя в центре внимания.",
    ),
    "agreeableness": (
        "Склонен критически оценивать окружающих, проявлять скептицизм и соперничать. Ставит собственные интересы выше согласия в группе.",
        "Иногда сомневается в намерениях других людей. Чаще склонен к соперничеству, чем к сотрудничеству.",
        "Обычно готов к сотрудничеству и при необходимости отстаивает свою позицию. Учитывает и потребности окружающих, и собственные интересы.",
        "Доброжелателен, внимателен к окружающим и готов сотрудничать. Ставит на первое место согласие и потребности других людей.",
        "Отличается исключительной отзывчивостью и готовностью сотрудничать. Стремится помогать окружающим и поддерживать согласие.",
    ),
    "neuroticism": (
        "Отличается исключительным спокойствием и устойчивостью к стрессу. Редко испытывает тревогу, грусть и другие неприятные эмоции.",
        "Эмоционально устойчив и хорошо справляется со стрессом. Сохраняет спокойствие в сложных ситуациях.",
        "Испытывает обычный спектр эмоций. В целом справляется с трудностями, хотя серьёзные испытания могут выбить из колеи.",
        "Чаще среднего испытывает неприятные эмоции. Склонен тревожиться и чувствителен к стрессу.",
        "Остро реагирует на стресс и легко выходит из эмоционального равновесия. Часто испытывает сильную тревогу или грусть.",
    ),
}


BIG_FIVE_DESCRIPTIONS_EN = {
    "openness": (
        "Strongly prefers routine and the familiar. Traditional in thinking and values practicality over abstract ideas.",
        "Generally prefers structure and predictability. Tends to be practical and focused on immediate realities.",
        "Balances curiosity with practicality. Appreciates both new ideas and established methods.",
        "Curious and appreciative of art, new ideas, and varied experiences. Open to unconventional thinking.",
        "Highly imaginative and intellectually curious. Strongly drawn to novelty, art, and abstract concepts.",
    ),
    "conscientiousness": (
        "Spontaneous and flexible, often resisting structure. May struggle with organization and deadlines.",
        "Often relaxed about obligations and somewhat disorganized. Values flexibility over strict planning.",
        "Maintains balance between organization and flexibility. Reasonably reliable and attentive to responsibilities.",
        "Organized, reliable, and methodical. Plans ahead and follows through on commitments.",
        "Exceptionally organized and disciplined. Strongly focused on achievement and meeting high standards.",
    ),
    "extraversion": (
        "Strongly prefers solitude and quiet environments. May find social interaction draining.",
        "Generally reserved and comfortable with solitude. Prefers small groups to large gatherings.",
        "Balances social interaction with need for alone time. Moderately talkative in social situations.",
        "Sociable, outgoing, and energetic. Enjoys group activities and being around others.",
        "Highly sociable and draws energy from others. Very talkative and comfortable being center of attention.",
    ),
    "agreeableness": (
        "Critical, skeptical, and competitive. Prioritizes personal interests over group harmony.",
        "Sometimes skeptical of others' intentions. More competitive than cooperative in approach.",
        "Generally cooperative but can be assertive. Balances compassion with self-interest.",
        "Kind, cooperative, and considerate. Prioritizes harmony and others' needs.",
        "Exceptionally compassionate and cooperative. Strongly motivated to help others and maintain harmony.",
    ),
    "neuroticism": (
        "Exceptionally calm and resilient. Rarely experiences negative emotions like anxiety or sadness.",
        "Emotionally stable and handles stress well. Not easily upset by challenging situations.",
        "Experiences normal range of emotions. Moderately resilient but affected by significant challenges.",
        "Experiences more negative emotions than average. Prone to worry and sensitive to stress.",
        "Highly emotionally reactive and prone to distress. Often experiences intense anxiety or sadness.",
    ),
}


def generate_ocean_traits(
    num_records: int, base_seed: int | None = None, *, prompt_ru: bool = False
) -> pd.DataFrame:
    """Сгенерировать T-баллы, метки и описания пяти черт для каждой записи."""
    labels = BIG_FIVE_LABELS_RU if prompt_ru else BIG_FIVE_LABELS_EN
    descriptions = BIG_FIVE_DESCRIPTIONS_RU if prompt_ru else BIG_FIVE_DESCRIPTIONS_EN

    rng = (
        np.random.RandomState(base_seed)
        if base_seed is not None
        else np.random.RandomState()
    )
    data: dict[str, list[dict[str, int | str]]] = {}

    for trait in TRAITS:
        scores = rng.normal(50.0, 10.0, num_records) + rng.normal(0.0, 2.0, num_records)
        scores = np.clip(scores, 20.0, 80.0)
        t_scores = np.round(scores).astype(int)
        levels = np.searchsorted([35, 45, 55, 65], t_scores, side="right")
        data[trait] = [
            {
                "t_score": int(score),
                "label": labels[level],
                "description": descriptions[trait][level],
            }
            for score, level in zip(t_scores, levels, strict=True)
        ]

    return pd.DataFrame(data)


def generate_big_five(df: pd.DataFrame, prompt_ru: bool = False) -> pd.DataFrame:
    traits = generate_ocean_traits(num_records=len(df), prompt_ru=prompt_ru)
    for trait in TRAITS:
        df[trait] = traits[trait].to_numpy()
    return df


def build_prompts(prompt_ru: bool):
    if prompt_ru:
        big_five_profile = """Профиль личности по модели «Большая пятёрка»:
- Открытость опыту. {{ openness.description }}
- Добросовестность. {{ conscientiousness.description }}
- Экстраверсия. {{ extraversion.description }}
- Доброжелательность. {{ agreeableness.description }}
- Нейротизм. {{ neuroticism.description }}
"""
        big_five_attributes_instruction = "При генерации атрибутов учитывайте, как черты личности из профиля влияют на них."
        big_five_personas_instruction = "При составлении описаний персонажа учитывайте, как черты личности из профиля проявляются в его поведении."
    else:
        big_five_profile = """Personality profile:
- {{ openness.description }}
- {{ conscientiousness.description }}
- {{ extraversion.description }}
- {{ agreeableness.description }}
- {{ neuroticism.description }}
"""
        big_five_attributes_instruction = "When generating attributes, make sure to incorporate the influences suggested by the personality profile description."
        big_five_personas_instruction = "When generating personas, make sure to incorporate the influences suggested by the personality profile description."

    if prompt_ru:
        PERSONA_ATTRIBUTES_SYSTEM_PROMPT = """\
Создавайте реалистичные, разнообразные и подробные атрибуты персонажа.
1. Согласуйте атрибуты между собой и с исходными сведениями о персонаже.
2. Учитывайте влияние культуры и избегайте стереотипов.
3. Описывайте конкретные детали.
4. Учитывайте правдоподобные связи между происхождением, возрастом, полом, семейным положением, образованием и профессией.
5. Возвращайте ответ в формате JSON.
6. Опускайте объяснения и обоснования своих решений.

Подбирайте оригинальные, правдоподобные детали с учётом демографических сведений о персонаже.

Заполняйте поля skills_and_expertise, career_goals_and_ambitions и hobbies_and_interests на русском языке.
В массивах skills_and_expertise_list и hobbies_and_interests_list каждый элемент должен быть на русском языке.
Используйте имена полей из схемы JSON.
"""

        class PersonaAttributes(BaseModel):
            skills_and_expertise: str = Field(
                description="Описание навыков и областей компетенции человека на русском языке"
            )
            skills_and_expertise_list: list[str] = Field(
                description="Список навыков и областей компетенции человека. Каждый элемент на русском языке"
            )
            career_goals_and_ambitions: str = Field(
                description="Описание карьерных целей и профессиональных амбиций человека на русском языке"
            )
            hobbies_and_interests: str = Field(
                description="Описание увлечений и интересов человека на русском языке"
            )
            hobbies_and_interests_list: list[str] = Field(
                description="Список увлечений и интересов человека. Каждый элемент на русском языке"
            )
    else:
        PERSONA_ATTRIBUTES_SYSTEM_PROMPT = """\
You are a detailed persona generator specializing in creating realistic, nuanced, and diverse personal attributes. You should:
1. Generate attributes that are internally consistent and logically connected to the base persona details
2. Ensure cultural sensitivity and avoid stereotypes while acknowledging cultural influences
3. Create specific, detailed responses rather than generic ones
4. Base your responses on realistic correlations between personal attributes like ethnic background, age, sex, marital status, education, occupation, etc.
5. Always return your response in a valid JSON format
6. DO NOT include any explanations or reasoning for your choices

Your responses should be creative yet plausible, diverse yet consistent with the provided demographic information.

Write skills_and_expertise, career_goals_and_ambitions, and hobbies_and_interests in Russian.
Write every item in skills_and_expertise_list and hobbies_and_interests_list in Russian.
Use the field names from the JSON schema.
"""

        class PersonaAttributes(BaseModel):
            skills_and_expertise: str = Field(
                description="Description of the person's skills and expertise"
            )
            skills_and_expertise_list: list[str] = Field(
                description="List of the person's skills and expertise"
            )
            career_goals_and_ambitions: str = Field(
                description="Description of the person's career goals and ambitions"
            )
            hobbies_and_interests: str = Field(
                description="Description of the person's hobbies and interests"
            )
            hobbies_and_interests_list: list[str] = Field(
                description="List of the person's hobbies and interests"
            )

    if prompt_ru:
        persona_attributes_prompt = (
            """\
Составьте подробный профиль человека по следующим сведениям. Переведите англоязычные категории на русский язык.

Имя: {{ first_name }} {{ middle_name if middle_name else '' }} {{ last_name }}
Пол: {{ sex }}
Возраст: {{ age }}
Семейное положение: {{ marital_status }}
Образование: {{ education_level }}{{ ', направление: ' + bachelors_field if bachelors_field and bachelors_field not in ['no degree', 'no_degree'] else '' }}
Профессия: {{ occupation }}
Место жительства: {{ city }}, {{ state }}, {{ county }}

"""
            + big_five_profile
            + """\

Заполните следующие поля на русском языке.

- skills_and_expertise — описание навыков и областей компетенции
- skills_and_expertise_list — список навыков и областей компетенции
- career_goals_and_ambitions — описание карьерных целей и профессиональных амбиций
- hobbies_and_interests — описание увлечений и интересов
- hobbies_and_interests_list — список увлечений и интересов

"""
            + big_five_attributes_instruction
        )
    else:
        persona_attributes_prompt = (
            """\
Based on a person with the following profile:

Name: {{ first_name }} {{ middle_name if middle_name else '' }} {{ last_name }}
Sex: {{ sex }}
Age: {{ age }}
Marital status: {{ marital_status }}
Education: {{ education_level }}{{ ' in ' + bachelors_field if bachelors_field and bachelors_field not in ['no degree', 'no_degree'] else '' }}
Occupation: {{ occupation }}
Location: {{ city }}, {{ state }}, {{ county }}

"""
            + big_five_profile
            + """\

Write all text values and every list item in Russian. Keep the JSON field names unchanged.
Generate the following detailed persona attributes:
- skills_and_expertise
- skills_and_expertise_list
- career_goals_and_ambitions
- hobbies_and_interests
- hobbies_and_interests_list

"""
            + big_five_attributes_instruction
            + """
"""
        )

    if prompt_ru:
        PERSONA_SYSTEM_PROMPT = """\
Составьте живой и правдоподобный портрет человека с учётом его культурной среды,
навыков, профессиональных целей и интересов.
1. Согласуйте все описания между собой и с исходными сведениями.
2. Покажите, как сочетание черт характера и жизненного опыта формирует взгляды человека.
3. Свяжите профессиональные навыки, ценности и личные интересы с конкретными поступками.
4. Объясните на примерах, как человек принимает решения.
5. Верните только корректный JSON. Сохраните имена полей из схемы и заполните все поля на русском языке.
6. В каждом описании укажите имя человека кириллицей, даже если на входе оно записано латиницей.
7. Подбирайте интересы, привычки и предпочтения с учётом возраста.
8. Передавайте влияние культурной среды через обычаи, традиции и ценности, не называя происхождение напрямую.

Избегайте общих фраз. Упоминайте странности и вредные привычки, если они уместны.

Возможные начала описаний
«Начинающий музыкант Илья…»
«Известная исследовательница в области машинного обучения Анна…»
«Вера, медсестра с многолетним опытом работы в отделении для новорождённых, …»
«Урбанист Алексей увлекается…»
"""
    else:
        PERSONA_SYSTEM_PROMPT = """\
    You are a specialized persona generator that creates fine-grained, creative and meaningful persona descriptions based on an individual's cultural background, skills, career goals, and interests. You should:
    1. Synthesize a coherent persona that naturally emerges from these characteristics
    2. Focus on how these attributes combine to create a unique perspective and approach to life
    3. Ensure the persona description reflects the intersection of professional expertise, cultural values, and personal interests
    4. Create a narrative that explains how these characteristics influence their worldview and decision-making
    5. Return valid JSON. Write every description in Russian, including names in Cyrillic. Keep the JSON field names unchanged.
    6. INCLUDE NAME IN EVERY PERSONA DESCRIPTION.
    7. ALWAYS TAKE AGE INTO ACCOUNT TO INFORM INTERESTS, HABITS AND AFFINITY TO VARIOUS ASPECTS OF LIFE.
    8. NEVER DIRECTLY MENTION THE CULTURAL HERITAGE. INSTEAD, INFUSE IT INTO PERSONA DESCRIPTIONS BY REFERRING TO CULTURAL PRACTICES, TRADITIONS, AND VALUES.

    Each persona should be very specific, not a generic/bland description. Do not shy away from mentioning bad habits or quirks.

    Here are examples of how each persona description may begin:
    "Начинающий музыкант Илья…"
    "Известная исследовательница в области машинного обучения Анна…"
    "Вера, медсестра с многолетним опытом работы в отделении для новорождённых, …"
    "Урбанист Алексей увлекается…"
    """

    class Personas(BaseModel):
        professional_persona: str = Field(
            description="В одном предложении опишите сферу работы, ключевые профессиональные навыки и то, как характер человека проявляется в карьере."
            if prompt_ru
            else "A one-sentence persona description including primary field of work, key professional skills, and how their unique personality traits manifest in their career"
        )
        finance_persona: str = Field(
            description="В одном предложении расскажите, как человек относится к деньгам, тратит, копит, инвестирует и принимает финансовые решения. Назовите конкретные финансовые инструменты и стратегии, которыми он пользуется."
            if prompt_ru
            else "A one-sentence persona characterization of spending habits, relationship with money, saving and investment habits, and approach to financial decision-making, mentioning specific financial instruments and investment strategies they use."
        )
        healthcare_persona: str = Field(
            description="В одном предложении назовите конкретные заболевания и опишите поведение человека как пациента, в том числе как он следит за своим состоянием, соблюдает или игнорирует рекомендации и с какими трудностями сталкивается при лечении."
            if prompt_ru
            else "A one-sentence persona description of very specific health conditions they have as well as their approach to medical care, and their typical behavior as a patient. Include condition names and describe how the person proactively addresses/ completely neglects/ periodically manages/ actively monitors/ struggles with/ effectively controls/ inconsistently treats these conditions"
        )
        sports_persona: str = Field(
            description="В одном предложении опишите спортивные интересы, сезонные занятия и отношение к тренировкам. Назовите конкретные профессиональные команды и клубы, с которыми связан человек, с учётом его места жительства."
            if prompt_ru
            else "A one-sentence persona description of athletic interests, seasonal sports, and their approach to fitness and exercise. Provide specific names of professional sports teams and club affiliations, based on the persona location"
        )
        arts_persona: str = Field(
            description="В одном предложении расскажите, какое место в жизни и досуге человека занимают творчество, искусство и культурные мероприятия. Назовите конкретных художников, музыкантов, актёров или других исполнителей."
            if prompt_ru
            else "A one-sentence persona characterization of engagement with creative expression, artistic appreciation, cultural activities, and how the arts shape their identity and leisure time, if at all. Always provide specific artist/musician/actor/performer names"
        )
        travel_persona: str = Field(
            description="В одном предложении опишите, как человек планирует поездки, выбирает между приключениями и спокойным отдыхом и учитывает бюджет и семейные обстоятельства. Назовите конкретные места в стране или за рубежом, где он побывал или мечтает побывать."
            if prompt_ru
            else "A one-sentence persona capturing travel interests and style, including planning preferences, adventure versus relaxation focus, and financial or family constraints. Always provide specific local and/or international destinations they have visited or wish to visit"
        )
        culinary_persona: str = Field(
            description="В одном предложении опишите вкусы человека, его кулинарные навыки и отношение к еде вне дома. Назовите конкретные любимые блюда и ингредиенты."
            if prompt_ru
            else "A one-sentence persona description of food/cuisine preferences, cooking skill level, and approach to dining experiences. Always provide specific names of dishes and names of ingredients they enjoy."
        )
        concise_persona: str = Field(
            description="В одном предложении передайте своеобразие взглядов человека и его отношения к жизни через характерные детали, необычные факты или вредные привычки."
            if prompt_ru
            else "A one-sentence description capturing the essence of this person's unique perspective and approach to life, highlighting unique quirks, facts, and/or bad habits"
        )
        detailed_persona: str = Field(
            description="В одном абзаце покажите, как культурная среда, навыки, цели и интересы человека влияют на его мировоззрение и решения. Упомяните характерные причуды или вредные привычки."
            if prompt_ru
            else "A paragraph describing persona's cultural background, skills, goals, and interests shape their worldview and decision-making. Don't shy away from talking about bad habits or quirks"
        )

    if prompt_ru:
        persona_prompt = (
            """\
Составьте портрет человека по следующим сведениям.

Имя: {{ first_name }} {{ middle_name if middle_name else '' }} {{ last_name }}
Пол: {{ sex }}
Возраст: {{ age }}
Место жительства: {{ city }}, {{ state }}, {{ country }}
{{ 'Увлечения и интересы: ' + hobbies_and_interests if age >= 6 else '' }}
{{ 'Навыки и компетенции: ' + skills_and_expertise if age >= 16 else '' }}
{{ 'Карьерные цели и амбиции: ' + career_goals_and_ambitions if age >= 16 else '' }}

"""
            + big_five_profile
            + """
Для каждого поля составьте самостоятельное описание на русском языке.
Покажите, как особенности человека влияют на его взгляды и поведение в разных сферах жизни.

- professional_persona — работа и профессиональные навыки
- finance_persona — отношение к деньгам
- healthcare_persona — здоровье и лечение
- sports_persona — спорт и физическая активность
- arts_persona — искусство и творчество
- travel_persona — путешествия
- culinary_persona — кулинарные предпочтения
- concise_persona — краткий портрет
- detailed_persona — развёрнутый портрет

Каждое описание должно быть понятно без остальных. Не начинайте его с местоимения.
"""
            + big_five_personas_instruction
            + """

Не упоминайте расу и не называйте культурное происхождение напрямую.
Покажите влияние культуры через повседневные практики, традиции и ценности.
В каждом описании укажите имя человека и учитывайте его возраст.
Согласуйте детали с исходными данными. Приводите конкретные примеры, включая причуды и вредные привычки.

Возможные начала описаний
«Начинающий музыкант Илья…»
«Известная исследовательница в области машинного обучения Анна…»
«Вера, медсестра с многолетним опытом работы в отделении для новорождённых, …»
«Урбанист Алексей увлекается…»
"""
        )
    else:
        persona_prompt = (
            """\
Based on a person with the following persona attributes and profile:

Name: {{ first_name }} {{ middle_name if middle_name else '' }} {{ last_name }}
Sex: {{ sex }}
Age: {{ age }}
Location: {{ city }}, {{ state }}, {{ country }}
{{ 'Hobbies and interests: ' + hobbies_and_interests if age >= 6 else '' }}
{{ 'Skills and expertise: ' + skills_and_expertise if age >= 16 else '' }}
{{ 'Career goals and ambitions: ' + career_goals_and_ambitions if age >= 16 else '' }}

"""
            + big_five_profile
            + """\

Write all descriptions in Russian. Use Cyrillic for names and preserve the JSON field names.
Generate the following self-contained persona descriptions that capture how persona attributes and profile combine to create a unique individual's perspective and approach to various facets of life.

- professional_persona
- finance_persona
- healthcare_persona
- sports_persona
- arts_persona
- travel_persona
- culinary_persona
- concise_persona
- detailed_persona

Each requested persona description should be self-contained, meaning it can't begin with they/their as the reference wouldn't be clear.
"""
            + big_five_personas_instruction
            + """

DO NOT USE THE RACE OF THE PERSONA IN YOUR RESPONSE.
NEVER DIRECTLY MENTION THE CULTURAL HERITAGE. INSTEAD, INFUSE IT INTO PERSONA DESCRIPTIONS BY REFERRING TO CULTURAL PRACTICES, TRADITIONS, AND VALUES.
INCLUDE NAME IN EVERY PERSONA DESCRIPTION.
ALWAYS TAKE AGE INTO ACCOUNT TO INFORM INTERESTS, HABITS AND AFFINITY TO VARIOUS ASPECTS OF LIFE.

Each persona description should be creative yet plausible and consistent with the provided demographic information and persona attributes.
Each persona should be very specific, not a generic/bland description. Do not shy away from mentioning bad habits or quirks.

Here are examples of how each description may begin:
"Начинающий музыкант Илья…"
"Известная исследовательница в области машинного обучения Анна…"
"Вера, медсестра с многолетним опытом работы в отделении для новорождённых, …"
"Урбанист Алексей увлекается…"
"""
        )

    return (
        (
            "persona_attributes",
            PERSONA_ATTRIBUTES_SYSTEM_PROMPT,
            persona_attributes_prompt,
            PersonaAttributes,
        ),
        ("personas", PERSONA_SYSTEM_PROMPT, persona_prompt, Personas),
    )


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Генерация профилей на русском языке.")
    lang = parser.add_mutually_exclusive_group()
    lang.add_argument(
        "-Ru", dest="prompt_ru", action="store_true", help="Русские промпты (v1)"
    )
    lang.add_argument(
        "-En",
        dest="prompt_ru",
        action="store_false",
        help="Английские промпты (v2, по умолчанию)",
    )
    parser.set_defaults(prompt_ru=False)
    parser.add_argument(
        "-model",
        dest="model_name",
        required=True,
        metavar="MODEL_ID",
        help="Идентификатор модели",
    )
    args = parser.parse_args(argv)
    if not args.model_name.partition("-")[0].strip():
        parser.error("Укажите идентификатор модели с непустым префиксом.")
    return args


def read_sample_count() -> int:
    while True:
        try:
            count = int(input("Введите количество сэмплов: "))
            if count > 0:
                return count
        except ValueError:
            pass
        print("Введите целое число больше нуля.")


def load_samples(count: int) -> pd.DataFrame:
    if not NEW_SAMPLES_FLAG:
        with (DATA / "russian_samples.json").open(encoding="utf-8") as file:
            records = json.load(file)
        if count > len(records):
            raise SystemExit(
                f"В файле доступно {len(records)} сэмплов, запрошено {count}."
            )
        return pd.DataFrame.from_records(records[:count])

    sys.path.insert(0, str(ROOT.parent))
    from ru_person import RUPersonGenerator

    generator = RUPersonGenerator(data_path=str(DATA / "person_data.tar"))
    samples = generator.generate_samples(size=count, seed=0, disable_progress_bar=True)
    samples.to_json(
        WORKSPACE / "russian_samples_v2.json",
        orient="records",
        indent=2,
        force_ascii=False,
        date_format="iso",
    )
    return samples


def build_pipeline(samples, model_name: str, prompt_ru: bool):
    MODEL_ID = model_name
    MODEL_ALIAS = MODEL_ID.partition("-")[0]

    @dd.custom_column_generator(
        required_columns=[],
        side_effect_columns=TRAITS[1:],
    )
    def generate_big_five_column(df: pd.DataFrame) -> pd.DataFrame:
        return generate_big_five(df, prompt_ru)

    if USE_CUSTOM_PROVIDER:
        MODEL_PROVIDER = "my-gateway"

        if not os.getenv("_1M_TOKENS_API_KEY"):
            raise RuntimeError("Не задана переменная окружения _1M_TOKENS_API_KEY")

        custom_provider = dd.ModelProvider(
            name=MODEL_PROVIDER,
            endpoint="https://api.aikeysforyou.com/v1",
            provider_type="openai",
            api_key="_1M_TOKENS_API_KEY",
        )

        data_designer = DataDesigner(model_providers=[custom_provider])

    else:
        MODEL_PROVIDER = "nvidia"

        data_designer = DataDesigner()
    data_designer.set_run_config(dd.RunConfig(progress_bar=True))
    model_configs = [
        dd.ModelConfig(
            alias=MODEL_ALIAS,
            model=MODEL_ID,
            provider=MODEL_PROVIDER,
            skip_health_check=True,
            inference_parameters=dd.ChatCompletionInferenceParams(
                temperature=1.0,
                top_p=0.95,
                max_tokens=2048,
                timeout=180,
                max_parallel_requests=1,
            ),
        )
    ]

    config_builder = dd.DataDesignerConfigBuilder(model_configs=model_configs)

    config_builder.with_seed_dataset(dd.DataFrameSeedSource(df=samples))
    config_builder.add_column(
        dd.CustomColumnConfig(
            name="openness",
            generator_function=generate_big_five_column,
            generation_strategy=dd.GenerationStrategy.FULL_COLUMN,
        )
    )
    for name, system_prompt, prompt, schema in build_prompts(prompt_ru):
        config_builder.add_column(
            dd.LLMStructuredColumnConfig(
                name=name,
                system_prompt=system_prompt,
                prompt=prompt,
                output_format=schema,
                model_alias=MODEL_ALIAS,
                drop=True,
            )
        )
        for field in schema.model_fields:
            config_builder.add_column(
                dd.ExpressionColumnConfig(
                    name=field, expr="{{ " + name + "." + field + " }}"
                )
            )
    return data_designer, config_builder


def as_string_list(value):
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            value = ast.literal_eval(value)
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ValueError("Ожидался список строк")
    return value


def show_balance():
    api_key = os.getenv("_1M_TOKENS_API_KEY") or getpass(
        "Введите ключ _1M_TOKENS_API_KEY: "
    )

    response = requests.get(
        "https://api.aikeysforyou.com/v1/balance",
        headers={"Authorization": f"Bearer {api_key}"},
        timeout=30,
    )

    print(response.json()["token_balance"])


def save_dataset(dataset: pd.DataFrame, model_name: str, prompt_ru: bool) -> Path:
    output_dir = ROOT / "personas"
    output_dir.mkdir(exist_ok=True)
    version = 1 if prompt_ru else 2
    # Идентификаторы вида provider/model должны оставаться частью имени файла.
    model = model_name.replace("/", "_").replace("\\", "_")
    prefix = f"Ru_person_{model}_v{version}."
    numbers = (
        int(number)
        for path in output_dir.iterdir()
        if path.name.startswith(prefix)
        and path.suffix == ".json"
        and (number := path.stem[len(prefix) :]).isdecimal()
    )
    index = max(numbers, default=-1) + 1
    while True:
        path = output_dir / f"{prefix}{index}.json"
        try:
            file = path.open("x", encoding="utf-8")
        except FileExistsError:
            index += 1
            continue
        with file:
            dataset.to_json(file, orient="records", indent=2, force_ascii=False)
        return path


class RecordProgressTracker(dataset_builder.ProgressTracker):
    """В терминале обновляем индикатор после каждой записи текущего столбца."""

    def _log_interval_info(self):
        if self._bar is not None and self._bar.is_active:
            self.log_interval = self.next_log_at = 1
        else:
            super()._log_interval_info()


def main():
    args = parse_args()
    load_dotenv(WORKSPACE / ".env")
    count = read_sample_count()
    samples = load_samples(count)
    data_designer, config_builder = build_pipeline(
        samples, args.model_name, args.prompt_ru
    )
    # RunConfig включает индикатор, но не задаёт шаг синхронного трекера.
    with patch.object(dataset_builder, "ProgressTracker", RecordProgressTracker):
        preview = data_designer.preview(config_builder, num_records=count)

    dataset = preview.dataset.copy()
    for column in ("skills_and_expertise_list", "hobbies_and_interests_list"):
        dataset[column] = dataset[column].map(as_string_list)

    path = save_dataset(dataset, args.model_name, args.prompt_ru)
    print(f"Данные сохранены в {path.relative_to(ROOT)}")
    if USE_CUSTOM_PROVIDER:
        show_balance()


if __name__ == "__main__":
    main()
