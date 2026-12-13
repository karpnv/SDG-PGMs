"""Build Uzbekistan count tables for people aged 18+ in the us_person (SDG-PGMs) schema.

Usage (from the project folder, after running the scrapers):
    python -m uz_person.build_uz_person_data data uz_person/data/person_data.tar

Same 20 parquet members, column names and dtypes as us_person/data/person_data.tar, so the
USPersonGenerator graph runs unchanged. Uzbek meaning of the US-named fields:
    zipcode          -> 7-digit SOATO district code (206 districts/cities)
    zip_prefix4      -> 4-digit SOATO region code (14 regions)
    zipcode_category -> "city" or "district"
    city / county    -> district name; state -> region name
    race_group       -> nationality (census 2026, 8 groups); ethnicity/race_broad/origin are single placeholders
    education_level  -> census levels; "bachelors" = higher, "graduate" = postgraduate (names kept: the
                        generator hard-codes them)
    bachelors_field  -> UNESCO UIS field of tertiary graduates, by sex (recent graduates applied to all ages)
    occupation       -> "labour_pool" / "not_in_workforce"; detailed_occupation -> industry sector (no
                        Uzbek occupation counts exist; siat has employment by sector and sex)
    names            -> interim: Wikidata (Uzbek citizens) + datacoon/russiannames for Russians
    street / unit    -> SYNTHETIC: common street names, invented weights
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from person_tables import (DEGREE_LEVELS, SEXES, address_tables, cat, check_schema, field_shares, labour_pool,
                           read_tar, spread_ages, translit, write_tar, zipf)

# siat age-group indicators: women 3132-3145, men 3146-3159, in this order
GROUPS = ["0_2", "3_5", "6_7", "8_15", "16_17", "18_19", "20_24", "25_29", "30_34", "35_39",
          "40_49", "50_59", "60_64", "65_plus"]
GROUP_SPAN = {"0_2": (0, 2), "3_5": (3, 5), "6_7": (6, 7), "8_15": (8, 15), "16_17": (16, 17),
              "18_19": (18, 19), "20_24": (20, 24), "25_29": (25, 29), "30_34": (30, 34),
              "35_39": (35, 39), "40_49": (40, 49), "50_59": (50, 59), "60_64": (60, 64), "65_plus": (65, 100)}

MIN_AGE = 18
ADULT_GROUPS = [g for g in GROUPS if GROUP_SPAN[g][0] >= MIN_AGE]

# --- Census 2026 press release (stat.uz, 13 Nov 2026), national figures, thousands or % ----------
# p.4 marital status of population 15+ by sex (thousand); married = registered + unregistered union,
# divorced = legally divorced + separated
MARITAL_BY_SEX = {"Male": {"never_married": 3263.5, "married": 9781.6 + 152.0, "widowed": 208.5, "divorced": 120.3 + 90.4},
                  "Female": {"never_married": 2187.5, "married": 9685.7 + 195.2, "widowed": 981.5, "divorced": 381.5 + 126.4}}
# p.6 educational attainment, % of each group; level order: higher+postgrad, specialised, general, basic, primary
EDU_LEVELS5 = ["higher", "specialised_secondary_vocational", "general_secondary", "basic_secondary", "primary"]
EDU_BY_AGE = {"15_24": [6.5, 18.1, 40.7, 23.6, 11.0], "25_49": [14.0, 45.7, 38.2, 2.1, 0.0],
              "50_54": [9.6, 40.6, 46.9, 2.8, 0.0], "55_59": [12.5, 35.8, 48.8, 2.9, 0.0],
              "60_64": [13.4, 28.0, 55.6, 3.0, 0.0], "65_69": [13.8, 25.2, 57.8, 3.1, 0.0],
              "70_plus": [15.5, 22.3, 58.4, 2.7, 1.1]}
HIGHER_BY_SEX_AGE = {"Male": dict(zip(EDU_BY_AGE, [6.7, 16.4, 10.0, 11.2, 17.0, 18.6, 22.7])),
                     "Female": dict(zip(EDU_BY_AGE, [6.3, 11.6, 9.2, 13.7, 10.1, 9.6, 9.1]))}
EDU_TOTAL = np.array([12.0, 35.8, 42.8, 6.9, 2.4])
EDU_BY_SEX = {"Male": np.array([13.9, 36.3, 40.4, 6.9, 2.5]), "Female": np.array([10.2, 35.4, 45.2, 6.9, 2.4])}
EDU_URBAN, EDU_RURAL = np.array([14.2, 39.7, 37.4, 6.4, 2.3]), np.array([9.3, 31.0, 49.6, 7.5, 2.6])
POSTGRAD_SHARE_OF_HIGHER = 41.8 / 3271.1  # p.5
EDU_LEVELS = ["no_education", "primary", "basic_secondary", "general_secondary",
              "specialised_secondary_vocational", "bachelors", "graduate"]
EDU_AGG = {"no_education": "X", "primary": "BAS", "basic_secondary": "BAS", "general_secondary": "INT",
           "specialised_secondary_vocational": "INT", "bachelors": "ADV", "graduate": "ADV"}

AGE_GROUP_MAP = {  # age_group -> (marital, education, bachelors, occupation)
    **{g: ("under_16", "under_8", "all", g) for g in ["0_2", "3_5", "6_7"]},
    "8_15": ("under_16", "8_15", "all", "8_15"),
    "16_17": ("15_19", "15_24", "all", "16_17"), "18_19": ("15_19", "15_24", "all", "18_19"),
    "20_24": ("20_24", "15_24", "all", "20_24"), "25_29": ("25_29", "25_49", "all", "25_29"),
    "30_34": ("30_34", "25_49", "all", "30_34"), "35_39": ("35_39", "25_49", "all", "35_39"),
    "40_49": ("40_49", "25_49", "all", "40_49"), "50_59": ("50_59", "50_59", "all", "50_59"),
    "60_64": ("60_69", "60_64", "all", "60_64"), "65_plus": ("65_plus", "65_plus", "all", "65_plus"),
}
MARITAL = ["never_married", "married", "widowed", "divorced"]
MARITAL_BANDS = ["15_19", "20_24", "25_29", "30_34", "35_39", "40_49", "50_59", "60_69", "70_plus"]
# ILO 5-year bands per age group (empty = children, not employed) and ILO broad band for the education effect
GROUP_BANDS = {g: [] for g in ["0_2", "3_5", "6_7", "8_15"]} | {
    "16_17": ["5YRBANDS_Y15-19"], "18_19": ["5YRBANDS_Y15-19"], "20_24": ["5YRBANDS_Y20-24"],
    "25_29": ["5YRBANDS_Y25-29"], "30_34": ["5YRBANDS_Y30-34"], "35_39": ["5YRBANDS_Y35-39"],
    "40_49": ["5YRBANDS_Y40-44", "5YRBANDS_Y45-49"], "50_59": ["5YRBANDS_Y50-54", "5YRBANDS_Y55-59"],
    "60_64": ["5YRBANDS_Y60-64"], "65_plus": ["5YRBANDS_YGE65"]}
GROUP_AGG_BAND = {g: "Y15-24" for g in ["16_17", "18_19", "20_24"]} | {
    g: "Y25-54" for g in ["25_29", "30_34", "35_39", "40_49", "50_59"]} | {"60_64": "Y55-64", "65_plus": "YGE65"}

# SYNTHETIC addresses: well-known Uzbek street names, Zipf weights; apartments mostly in cities
STREETS = [f"{n} koʻchasi" for n in ["Amir Temur", "Alisher Navoiy", "Mustaqillik", "Bobur", "Mirzo Ulugʻbek",
                                     "Ibn Sino", "Navroʻz", "Bunyodkor", "Yangi hayot", "Tinchlik", "Doʻstlik",
                                     "Bogʻishamol", "Paxtakor", "Guliston", "Istiqlol", "Mehnat", "Yoshlik",
                                     "Bahor", "Gulzor", "Oʻzbekiston"]]
FLATS = [f"xonadon {n}" for n in range(1, 81)]
ADDRESSES = {"city": (zipf(STREETS), {"": 0.35} | {f: 0.65 / len(FLATS) for f in FLATS}),
             "district": (zipf(STREETS), {"": 0.9} | {f: 0.1 / len(FLATS) for f in FLATS})}


def load(data):
    rd = lambda f: pd.read_csv(data / "uz" / f, dtype={"code": str, "period": str})  # noqa: E731
    return {"pop": rd("population.csv"), "age": rd("age_sex.csv"), "mar": rd("marital_age_sex.csv"),
            "emp": rd("employment.csv"),
            "census_age": pd.read_csv(data / "uz/census2026_age_sex_by_region.csv"),
            "census_eth": pd.read_csv(data / "uz/census2026_ethnicity_sex_by_region.csv"),
            "ilo_rate": pd.read_csv(data / "uz/ilo_EMP_DWAP_SEX_AGE_RT_A.csv"),
            "ilo_age_edu": pd.read_csv(data / "uz/ilo_EMP_DWAP_SEX_AGE_EDU_RT_A.csv"),
            "fields": field_shares(data / "uz/uis_fields.csv")}


def geography(src):
    p = src["pop"][(src["pop"].period == "2026")]
    tot = p[p.indicator_id == 246]
    regions = tot[tot.level == "region"].set_index("code")["area_or_category_en"]
    d = tot[tot.level == "district"][["code", "area_or_category_en"]].rename(columns={"area_or_category_en": "name"})
    urban = p[(p.indicator_id == 248) & (p.level == "district")].set_index("code").value
    d["urban_share"] = d.code.map(urban / tot[tot.level == "district"].set_index("code").value).clip(0, 1)
    d["region"] = d.code.str[:4].map(regions)
    assert d.region.notna().all(), "district without region"
    return d, regions


def age_tables(src, geo):
    a = src["age"][(src["age"].period == "2026") & (src["age"].level == "district") & (src["age"].indicator_id >= 3132)]
    age_sex = pd.DataFrame({"zipcode": a.code, "age_group": [GROUPS[(i - 3132) % 14] for i in a.indicator_id],
                            "sex": ["Female" if i < 3146 else "Male" for i in a.indicator_id],
                            "count": a.value.round().astype("int64")}).reset_index(drop=True)
    assert len(age_sex) == len(geo) * 28, "age x sex table incomplete"
    # single-year ages: census 5-year bands x sex (national)
    c = src["census_age"]
    c = c[(c.region == "Republic of Uzbekistan") & (c.age_group != "Total")]
    bands = [(int(r.age_group.split("-")[0].split()[0]), int(r.age_group.split("-")[1]) if "-" in r.age_group else None,
              r.females, r.males) for _, r in c.iterrows()]
    group_of = lambda age: next(k for k, (s, e) in GROUP_SPAN.items() if s <= age <= e)  # noqa: E731
    age_dist = spread_ages(bands, group_of)
    return (age_sex[age_sex.age_group.isin(ADULT_GROUPS)].copy(),
            age_dist[age_dist.age >= MIN_AGE].copy())


def by_group(age_sex, key_of_group):
    """District x sex population summed over the age_group -> key mapping."""
    df = age_sex.assign(key=age_sex.age_group.map(key_of_group))
    return df.groupby(["zipcode", "sex", "key"], observed=True)["count"].sum().reset_index()


def census_pop(src, bands):
    """National census population by sex for '65_69'-style band names built from 5-year rows."""
    c = src["census_age"]
    c = c[(c.region == "Republic of Uzbekistan") & (c.age_group != "Total")]
    lo = c.age_group.str.extract(r"^(\d+)")[0].astype(int)
    out = {}
    for b in bands:
        s, e = (int(x) if x != "plus" else 200 for x in b.split("_"))
        sel = c[(lo >= s) & (lo <= e)]
        out[b] = {"Male": sel.males.sum(), "Female": sel.females.sum()}
    return out


def marital_table(src, age_sex):
    m = src["mar"][src["mar"].period == "2025"]
    # siat shares are P(age band | status, sex) in %; times census status totals -> counts
    counts = {}
    for _, r in m.iterrows():
        k = r.indicator_id - 3993
        sex = "Female" if k < 36 else "Male"
        status, band = MARITAL[(k % 36) // 9], MARITAL_BANDS[k % 9]
        counts[(sex, band, status)] = r.value / 100 * MARITAL_BY_SEX[sex][status]
    for sex in SEXES:
        for status in MARITAL:
            s = sum(counts[(sex, b, status)] for b in MARITAL_BANDS)
            assert 99 < s / MARITAL_BY_SEX[sex][status] * 100 < 101, f"marital shares off: {sex} {status}"
    pops = census_pop(src, ["60_64", "65_69"])
    probs = {}
    for sex in SEXES:
        for band in MARITAL_BANDS[:-2]:
            probs[(sex, band)] = np.array([counts[(sex, band, s)] for s in MARITAL])
        w65 = pops["65_69"][sex] / (pops["60_64"][sex] + pops["65_69"][sex])  # 65-69 part of the 60-69 band
        probs[(sex, "60_69")] = np.array([counts[(sex, "60_69", s)] for s in MARITAL])
        probs[(sex, "65_plus")] = w65 * probs[(sex, "60_69")] + np.array([counts[(sex, "70_plus", s)] for s in MARITAL])
        probs[(sex, "under_16")] = np.array([1.0, 0, 0, 0])
    pop = by_group(age_sex, {g: v[0] for g, v in AGE_GROUP_MAP.items()})
    rows = [{"zipcode": r.zipcode, "sex": r.sex, "age_group_marital": r.key, "marital_status": st,
             "count": int(round(r["count"] * p / probs[(r.sex, r.key)].sum()))}
            for _, r in pop.iterrows() for st, p in zip(MARITAL, probs[(r.sex, r.key)])]
    return pd.DataFrame(rows)


def education_probs(src):
    pops = census_pop(src, ["50_54", "55_59", "65_69", "70_plus"])
    tot = lambda b: pops[b]["Male"] + pops[b]["Female"]  # noqa: E731
    bands = dict(EDU_BY_AGE)
    bands["50_59"] = (np.array(EDU_BY_AGE["50_54"]) * tot("50_54") + np.array(EDU_BY_AGE["55_59"]) * tot("55_59")) / (tot("50_54") + tot("55_59"))
    bands["65_plus"] = (np.array(EDU_BY_AGE["65_69"]) * tot("65_69") + np.array(EDU_BY_AGE["70_plus"]) * tot("70_plus")) / (tot("65_69") + tot("70_plus"))
    higher = {s: {**HIGHER_BY_SEX_AGE[s],
                  "50_59": (HIGHER_BY_SEX_AGE[s]["50_54"] * pops["50_54"][s] + HIGHER_BY_SEX_AGE[s]["55_59"] * pops["55_59"][s]) / (pops["50_54"][s] + pops["55_59"][s]),
                  "65_plus": (HIGHER_BY_SEX_AGE[s]["65_69"] * pops["65_69"][s] + HIGHER_BY_SEX_AGE[s]["70_plus"] * pops["70_plus"][s]) / (pops["65_69"][s] + pops["70_plus"][s])}
              for s in SEXES}
    out = {}
    for band in ["15_24", "25_49", "50_59", "60_64", "65_plus"]:
        for s in SEXES:
            p = np.array(bands[band], float) / 100
            p[1:] *= EDU_BY_SEX[s][1:] / EDU_TOTAL[1:]  # sex tilt on the non-higher levels
            p[0] = higher[s][band] / 100  # higher-ed share by sex x age is published exactly
            p[1:] *= (1 - p[0]) / p[1:].sum()
            out[(s, band)] = p
    return out


def education_table(src, age_sex, geo):
    base = education_probs(src)
    u = geo.set_index("code").urban_share
    pop = by_group(age_sex, {g: v[1] for g, v in AGE_GROUP_MAP.items()})
    rows = []
    for _, r in pop.iterrows():
        if r.key == "under_8":
            p7 = dict.fromkeys(EDU_LEVELS, 0.0) | {"no_education": 1.0}
        elif r.key == "8_15":
            p7 = dict.fromkeys(EDU_LEVELS, 0.0) | {"primary": 1.0}
        else:
            ud = u[r.zipcode]
            p = base[(r.sex, r.key)] * (ud * EDU_URBAN + (1 - ud) * EDU_RURAL) / EDU_TOTAL  # district urban mix
            p /= p.sum()
            p5 = dict(zip(EDU_LEVELS5, p))
            p7 = {"no_education": 0.0, "primary": p5["primary"], "basic_secondary": p5["basic_secondary"],
                  "general_secondary": p5["general_secondary"],
                  "specialised_secondary_vocational": p5["specialised_secondary_vocational"],
                  "bachelors": p5["higher"] * (1 - POSTGRAD_SHARE_OF_HIGHER),
                  "graduate": p5["higher"] * POSTGRAD_SHARE_OF_HIGHER}
        rows += [{"zipcode": r.zipcode, "sex": r.sex, "age_group_education": r.key, "education_level": lv,
                  "count": int(round(r["count"] * p7[lv]))} for lv in EDU_LEVELS]
    return pd.DataFrame(rows)


def bachelors_table(src, age_sex):
    pop = age_sex.groupby(["zipcode", "sex"])["count"].sum().reset_index()
    rows = [{"zipcode": r.zipcode, "sex": r.sex, "age_group_bachelors": "all", "bachelors_field": f,
             "count": int(round(r["count"] * w))} for _, r in pop.iterrows() for f, w in src["fields"][r.sex].items()]
    return pd.DataFrame(rows)


def occupation_tables(src):
    """occupation | education, age = labour_pool (male employment rate) vs not_in_workforce;
    detailed | occupation, sex = industry sector, with women thinned to their lower employment rate."""
    p_emp = labour_pool(src["ilo_rate"], src["ilo_age_edu"], GROUP_BANDS, GROUP_AGG_BAND, year=2020)
    fields = list(src["fields"]["Male"].index)
    levels = [lv for lv in EDU_LEVELS if lv not in DEGREE_LEVELS] + [f"{d}-{f}" for d in DEGREE_LEVELS for f in fields]
    rows = []
    for lv in levels:
        for g in GROUPS:
            p = p_emp[(g, EDU_AGG[lv.split("-")[0]])]
            rows += [{"education_level_bachelors": lv, "age_group_occupation": g, "occupation": "labour_pool", "count": 1e4 * p},
                     {"education_level_bachelors": lv, "age_group_occupation": g, "occupation": "not_in_workforce", "count": 1e4 * (1 - p)}]
    occ = pd.DataFrame(rows)

    e = src["emp"]
    latest = e[e.indicator_id == 4139].period.max()
    r = src["ilo_rate"]
    r = r[r.time == 2020].set_index(["sex", "classif1"]).obs_value
    k = r[("SEX_F", "AGE_5YRBANDS_YGE15")] / r[("SEX_M", "AGE_5YRBANDS_YGE15")]
    det = []
    for sex, ind, thin in [("Female", 4139, k), ("Male", 4140, 1.0)]:
        s = e[(e.indicator_id == ind) & (e.period == latest)]
        share = s.value / s.value.sum()
        det += [{"occupation": "labour_pool", "sex": sex, "detailed_occupation": n, "count": int(round(1e5 * thin * w))}
                for n, w in zip(s.area_or_category_en, share)]
        det += [{"occupation": "labour_pool", "sex": sex, "detailed_occupation": "not_in_workforce", "count": int(round(1e5 * (1 - thin)))},
                {"occupation": "not_in_workforce", "sex": sex, "detailed_occupation": "not_in_workforce", "count": 100000}]
    return occ, pd.DataFrame(det)


def ethnicity_tables(src, regions):
    c = src["census_eth"][src["census_eth"].ethnicity != "Total"]
    code_of = {v.lower().replace(" region", ""): k for k, v in regions.items()}
    c = c[c.region != "Republic of Uzbekistan"].assign(
        zip_prefix4=lambda d: d.region.str.lower().str.replace(" region", "").map(code_of))
    assert c.zip_prefix4.notna().all(), "census region not matched to SOATO"
    race = pd.DataFrame({"zip_prefix4": c.zip_prefix4, "race_broad": "all", "race_group": c.ethnicity, "count": c.total})
    tot = c.groupby("zip_prefix4").total.sum().reset_index()
    eth_total = pd.DataFrame({"zip_prefix4": tot.zip_prefix4, "ethnicity": "n/a", "count": tot.total})
    race_eth = eth_total.assign(race_broad="all")[["zip_prefix4", "ethnicity", "race_broad", "count"]]
    eth_origin = eth_total.assign(origin="not_applicable")[["zip_prefix4", "ethnicity", "origin", "count"]]
    return race, eth_total, race_eth, eth_origin, sorted(c.ethnicity.unique())


# Editorial corrections from report.md; keys use the transliterated spelling.
# Genadiy / Genadevich / Genadevna remain valid source variants.
FIRST_NAME_FIXES = {"Aleksanr": "Aleksandr", "Aleksand": "Aleksandr"}
FIRST_NAME_SEX_FIXES = {"Alisher": "male", "Shukurjon": "male", "Anush": "female", "Ninel": "female"}
EXCLUDED_FIRST_NAMES = {"Hope", "Arutyunyan"}
MIDDLE_NAME_FIXES = {"Vladimrovna": "Vladimirovna", "Nikitovich": "Nikitich", "Nikitovna": "Nikitichna"}
EXCLUDED_MIDDLE_NAMES = {"Anushovna"}
SURNAME_FIXES = {"Abdurakhmanova": "Abdurakhmanov"}


def name_tables(data, backgrounds):
    """Interim names: Uzbek-citizen names on Wikidata (CC0) minus Slavic ones; Russians from
    datacoon/russiannames (BSD-3), transliterated. 'Other' mixes both half and half."""
    rn = data / "raw/ru/russiannames"
    first_ru, mid_ru, sur_ru = (pd.read_parquet(rn / f"{f}.parquet").copy() for f in ["names", "midnames", "surnames"])

    def spelling(values, fixes):
        return values.map(lambda v: translit(v.strip()) if isinstance(v, str) else v).replace(fixes)

    # Apply corrections before pooling and before constructing patronymics, so
    # invalid first names cannot also become fathers' names.
    first_ru["text"] = spelling(first_ru.text, FIRST_NAME_FIXES)
    for name, sex in FIRST_NAME_SEX_FIXES.items():
        first_ru.loc[first_ru.text == name, "gender"] = {"male": "m", "female": "f"}[sex]
    first_ru = first_ru[~first_ru.text.isin(EXCLUDED_FIRST_NAMES)].copy()
    mid_ru["text"] = spelling(mid_ru.text, MIDDLE_NAME_FIXES)
    mid_ru["fname"] = spelling(mid_ru.fname, FIRST_NAME_FIXES)
    mid_ru = mid_ru[~mid_ru.text.isin(EXCLUDED_MIDDLE_NAMES | EXCLUDED_FIRST_NAMES)
                    & ~mid_ru.fname.isin(EXCLUDED_FIRST_NAMES)].copy()
    sur_ru["text"] = spelling(sur_ru.text, SURNAME_FIXES)

    # spelling variants: Sergej/Sergey, Yelena/Elena, Yevgeny/Evgeniy, Artyom/Artem, Alexander/Aleksandr
    def norm(s):
        if not isinstance(s, str):
            return ""
        s = s.lower().replace("x", "ks").replace("yo", "e").replace("ye", "e").replace("j", "y")
        return s.replace("iy", "y").replace("ander", "andr")

    slav = {norm(translit(t)) for t, e in zip(first_ru.text, first_ru.ethnic) if e is not None and "slav" in list(e)}
    wd = data / "raw/uz/wikidata"
    given = pd.read_csv(wd / "given_names_uz_citizens.csv").copy()
    given["name"] = spelling(given.name, FIRST_NAME_FIXES)
    for name, sex in FIRST_NAME_SEX_FIXES.items():
        given.loc[given.name == name, "sex"] = sex
    given = given[given.name.str.fullmatch(r"[A-Za-z'‘’ -]+", na=False)
                  & ~given.name.isin(EXCLUDED_FIRST_NAMES) & ~given.name.map(norm).isin(slav)]
    fam = pd.read_csv(wd / "family_names_uz_citizens.csv").copy()
    fam["name"] = spelling(fam.name, SURNAME_FIXES)
    ru_common = {norm(translit(t)) for t in sur_ru[sur_ru.gender == "m"].nlargest(500, "count").text}
    # Keep explicitly corrected Uzbek surnames even if their male form is also
    # found in the Russian pool; otherwise the correction could delete them.
    ru_common.difference_update(norm(name) for name in SURNAME_FIXES.values())
    fam = fam[(fam.sex == "male") & fam.name.str.fullmatch(r"[A-Za-z'‘’ -]+", na=False) & ~fam.name.map(norm).isin(ru_common)]

    def top(df, gender, n):
        # Merge spelling variants before the cutoff, preserving combined counts.
        s = df[df.gender == gender].groupby("text")["count"].sum().nlargest(n)
        s.index.name = None
        return s

    uz_first = {"Male": given[given.sex == "male"].groupby("name")["n"].sum(),
                "Female": given[given.sex == "female"].groupby("name")["n"].sum()}
    ru_first = {"Male": top(first_ru, "m", 300), "Female": top(first_ru, "f", 300)}
    uz_mid = {"Male": uz_first["Male"].rename(lambda s: f"{s} oʻgʻli"), "Female": uz_first["Male"].rename(lambda s: f"{s} qizi")}
    ru_mid = {"Male": top(mid_ru, "m", 300), "Female": top(mid_ru, "f", 300)}
    # Store only masculine surnames; the existing sample step feminizes them.
    uz_last = fam.groupby("name")["n"].sum()
    ru_last = top(sur_ru, "m", 2000)

    def pick(bg, uz, ru):
        def norm_w(s):
            total = s.sum()
            if s.empty or not np.isfinite(total) or total <= 0:
                raise ValueError(f"Empty or invalid name pool for {bg} after corrections.")
            return s / total
        if bg == "Russians":
            return norm_w(ru)
        if bg == "Other":
            return norm_w(uz).mul(0.5).add(norm_w(ru).mul(0.5), fill_value=0)
        return norm_w(uz)

    def matrix(uz, ru, by_sex):
        cols = pd.MultiIndex.from_product([backgrounds, SEXES], names=[None, "group"]) if by_sex else pd.Index(backgrounds)
        series = {(bg, s) if by_sex else bg: pick(bg, uz[s] if by_sex else uz, ru[s] if by_sex else ru)
                  for bg in backgrounds for s in (SEXES if by_sex else [None])}
        m = pd.DataFrame(series).reindex(columns=cols).fillna(0.0)
        m.index = pd.CategoricalIndex(m.index)
        return m

    return matrix(uz_last, ru_last, False), matrix(uz_first, ru_first, True), matrix(uz_mid, ru_mid, True)


def build(data):
    src = load(data)
    geo, regions = geography(src)
    age_sex, age_dist = age_tables(src, geo)
    total = age_sex.groupby("zipcode")["count"].sum().reset_index()
    total["zipcode_category"] = total.zipcode.map(
        geo.set_index("code").name.str.lower().str.endswith("city").map({True: "city", False: "district"}))
    total["zip_prefix4"] = total.zipcode.str[:4]
    race, eth_total, race_eth, eth_origin, backgrounds = ethnicity_tables(src, regions)
    occ, det = occupation_tables(src)
    occ = occ[occ.age_group_occupation.isin(ADULT_GROUPS)].copy()
    last, first, middle = name_tables(data, backgrounds)
    streets, units = address_tables(ADDRESSES)
    agm = pd.DataFrame([(g, *v) for g, v in AGE_GROUP_MAP.items() if g in ADULT_GROUPS],
                       columns=["age_group", "age_group_marital", "age_group_education", "age_group_bachelors", "age_group_occupation"])
    return {
        "total_dist": cat(total[["zipcode", "zipcode_category", "zip_prefix4", "count"]], ["zipcode", "zipcode_category", "zip_prefix4"]),
        "age_dist": cat(age_dist, ["age_group", "sex"]),
        "age_sex_dist": cat(age_sex, ["zipcode", "age_group", "sex"]),
        "city_state_dist": cat(geo.rename(columns={"code": "zipcode", "name": "city", "region": "state"})[["zipcode", "city", "state"]].reset_index(drop=True), ["zipcode", "city", "state"]),
        "county_dist": cat(geo.rename(columns={"code": "zipcode", "name": "county"})[["zipcode", "county"]].reset_index(drop=True), ["county"]),
        "marital_dist": cat(marital_table(src, age_sex), ["zipcode", "sex", "age_group_marital", "marital_status"]),
        "education_dist": cat(education_table(src, age_sex, geo), ["zipcode", "sex", "age_group_education", "education_level"]),
        "bachelors_dist": cat(bachelors_table(src, age_sex), ["zipcode", "sex", "age_group_bachelors", "bachelors_field"]),
        "occupation_dist": cat(occ, ["education_level_bachelors", "age_group_occupation", "occupation"]),
        "detailed_occupation_dist": cat(det, ["occupation", "sex", "detailed_occupation"]),
        "race_dist": cat(race.reset_index(drop=True), ["zip_prefix4", "race_broad", "race_group"]),
        "ethnicity_dist": cat(eth_origin, ["zip_prefix4", "ethnicity", "origin"]),
        "ethnicity_total_dist": cat(eth_total, ["zip_prefix4", "ethnicity"]),
        "race_ethnicity_dist": cat(race_eth, ["zip_prefix4", "ethnicity", "race_broad"]),
        "last_name_dist": last, "first_name_dist": first, "middle_name_dist": middle,
        "street_name_dist": streets, "unit_dist": units,
        "age_group_map": cat(agm, ["age_group_marital", "age_group_education", "age_group_bachelors", "age_group_occupation"]),
    }


def check(out):
    """Re-read the tar: schema checks, then national figures against census 2026."""
    t = read_tar(out)
    n = check_schema(t)
    pop = t["age_sex_dist"]["count"].sum()
    e = t["education_dist"]
    hi = e[e.education_level.isin(DEGREE_LEVELS)]["count"].sum() / e["count"].sum()
    m = t["marital_dist"]
    married = m[m.marital_status == "married"]["count"].sum() / m["count"].sum()
    r = t["race_dist"]
    uzb = r[r.race_group == "Uzbeks"]["count"].sum() / r["count"].sum()
    assert (t["age_dist"].age >= MIN_AGE).all(), "underage people in age_dist"
    assert pop == t["total_dist"]["count"].sum(), "population totals differ"
    assert 24e6 < pop < 27e6 and 0.10 < hi < 0.14 and 0.62 < married < 0.78 and 0.88 < uzb < 0.91, (pop, hi, married, uzb)
    print(f"check ok: {len(t)} tables, {n} districts, pop {pop:,}, higher-ed (18+) {hi:.1%}, married (18+) {married:.1%}, "
          f"Uzbeks {uzb:.1%}, {t['bachelors_dist'].bachelors_field.nunique()} fields, names: {len(t['first_name_dist'])} first, "
          f"{len(t['last_name_dist'])} last, {len(t['middle_name_dist'])} patronymic")


if __name__ == "__main__":
    data_dir, out_path = Path(sys.argv[1]), Path(sys.argv[2])
    write_tar(build(data_dir), out_path)
    check(out_path)
