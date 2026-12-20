"""Shared helpers for building us_person-format count tables (Uzbekistan, Russia)."""
import io
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd
import smart_open

SEXES = ["Female", "Male"]
DEGREE_LEVELS = ["bachelors", "graduate"]  # hard-coded in USPersonGenerator
MEMBERS = {
    "total_dist": "population_by_zipcode.parquet",
    "age_dist": "age_by_age_group_sex.parquet",
    "age_sex_dist": "age_group_sex_by_zipcode.parquet",
    "geography_dist": "geography_by_zipcode.parquet",
    "marital_dist": "marital_status_by_age_sex_zipcode.parquet",
    "education_dist": "education_by_age_sex_zipcode.parquet",
    "bachelors_dist": "bachelors_field_by_age_sex_zipcode.parquet",
    "occupation_dist": "occupation_by_education_age.parquet",
    "detailed_occupation_dist": "detailed_occupation_by_occupation_sex.parquet",
    "race_dist": "race_group_by_zip_prefix_race_broad.parquet",
    "ethnicity_dist": "ethnicity_origin_by_zip_prefix_ethnicity.parquet",
    "ethnicity_total_dist": "ethnicity_by_zip_prefix.parquet",
    "race_ethnicity_dist": "race_broad_by_zip_prefix_ethnicity.parquet",
    "last_name_dist": "last_name_by_ethnic_background.parquet",
    "first_name_dist": "first_name_by_ethnic_background_sex.parquet",
    "middle_name_dist": "middle_name_by_ethnic_background_sex.parquet",
    "age_group_map": "age_group_map.parquet",
    "age_education_constraints": "age_education_constraints.parquet",
}
CYR = dict(zip("абвгдеёжзийклмнопрстуфхцчшщъыьэюя",
               ["a", "b", "v", "g", "d", "e", "yo", "zh", "z", "i", "y", "k", "l", "m", "n", "o", "p", "r", "s",
                "t", "u", "f", "kh", "ts", "ch", "sh", "shch", "", "y", "", "e", "yu", "ya"]))


def translit(s):
    """Russian Cyrillic -> Latin, passport-style; title-cases each word."""
    out = "".join(CYR.get(c.lower(), c.lower()) for c in str(s))
    return " ".join(w[:1].upper() + w[1:] for w in out.split(" "))


def cat(df, cols):
    for c in cols:
        df[c] = df[c].astype("category")
    return df


def spread_ages(bands, group_of, open_end=100, decay=0.8):
    """bands: rows (lo, hi or None for open-ended, female, male) -> single-year age rows.
    shortcut: ages spread evenly inside a band; the open band decays geometrically to open_end."""
    rows = []
    for lo, hi, female, male in bands:
        ages = np.arange(lo, (hi if hi is not None else open_end) + 1)
        w = np.ones(len(ages)) if hi is not None else decay ** np.arange(len(ages))
        w = w / w.sum()
        for sex, total in [("Female", female), ("Male", male)]:
            rows += [{"age_group": group_of(a), "sex": sex, "age": int(a), "count": int(round(total * s))}
                     for a, s in zip(ages, w)]
    return pd.DataFrame(rows)


def ilo_index(df, year=None):
    year = year or df.time.max()
    cols = ["sex", "classif1"] + (["classif2"] if "classif2" in df and df.classif2.notna().any() else [])
    return df[df.time == year].set_index(cols).obs_value


def labour_pool(rate5, rate_edu, group_bands, group_agg_band, year=None):
    """P(employed | age group, education aggregate) for men: male employment odds by 5-year band times the
    male odds ratio of each education level within ILO's broad age band (same survey year)."""
    r = ilo_index(rate5, year) / 100
    e = ilo_index(rate_edu, year) / 100
    odds = lambda p: p / (1 - p)  # noqa: E731
    out = {}
    for g, bands in group_bands.items():
        if not bands:
            out.update({(g, a): 0.0 for a in ["ADV", "INT", "BAS", "X"]})
            continue
        base = np.mean([r[("SEX_M", f"AGE_{b}")] for b in bands])
        band = group_agg_band[g]
        tot = e.get(("SEX_M", f"AGE_AGGREGATE_{band}", "EDU_AGGREGATE_TOTAL"))
        for a in ["ADV", "INT", "BAS", "X"]:
            v = e.get(("SEX_M", f"AGE_AGGREGATE_{band}", f"EDU_AGGREGATE_{a}"))
            if a == "X" and (v is None or pd.isna(v)):  # no schooling: fall back to both sexes, 25-54
                v, tot_x = e.get(("SEX_T", "AGE_AGGREGATE_Y25-54", "EDU_AGGREGATE_X")), e.get(("SEX_T", "AGE_AGGREGATE_Y25-54", "EDU_AGGREGATE_TOTAL"))
                ratio = odds(v) / odds(tot_x) if v is not None and pd.notna(v) else 0.5
            else:
                ratio = odds(v) / odds(tot) if v is not None and pd.notna(v) and tot is not None else 1.0
            o = odds(min(base, 0.999)) * ratio
            out[(g, a)] = o / (1 + o)
    return out


def field_shares(uis_csv):
    """UNESCO UIS % of tertiary graduates by field -> {sex: Series(field -> share)}; Total if no sex split."""
    u = pd.read_csv(uis_csv)
    out = {}
    for sex in SEXES:
        s = u[u.sex == sex] if (u.sex == sex).any() else u[u.sex == "Total"]
        out[sex] = s.set_index("field").value / s.value.sum()
    return out

def write_tar(tables, out):
    out.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(out, "w") as tar:
        for key, member in MEMBERS.items():
            buf = io.BytesIO()
            tables[key].to_parquet(buf)
            info = tarfile.TarInfo(member)
            info.size = buf.tell()
            buf.seek(0)
            tar.addfile(info, buf)


def read_tar(path, members=None):
    """Read current tables, adapting the geography of existing archives."""
    members = MEMBERS if members is None else members
    stream = smart_open.open(str(path), "rb") if isinstance(path, (str, Path)) else path
    with stream, tarfile.open(fileobj=stream) as tar:
        def table(member):
            return pd.read_parquet(io.BytesIO(tar.extractfile(member).read()))

        tables = {}
        for key, member in members.items():
            if key == "age_education_constraints" and member not in tar.getnames():
                continue
            if key == "geography_dist" and member not in tar.getnames():
                # Legacy city duplicated county. Keep county's value and the
                # region, without inventing a city or changing territory names.
                area = table("county_by_zipcode.parquet")[["zipcode", "county"]]
                region = table("city_state_by_zipcode.parquet")[["zipcode", "state"]]
                tables[key] = area.merge(region, on="zipcode", validate="1:1").rename(
                    columns={"county": "administrative_area"}
                )
            else:
                tables[key] = table(member)
        return tables


def check_schema(t):
    """What USPersonGenerator relies on: shared categories line up across tables, counts are valid."""
    z = set(t["total_dist"].zipcode)
    for k in ["age_sex_dist", "marital_dist", "education_dist", "bachelors_dist", "geography_dist"]:
        assert set(t[k].zipcode) == z, f"{k}: zipcodes differ"
    assert set(t["total_dist"].zipcode.str[:4]) == set(t["total_dist"].zip_prefix4) == set(t["race_dist"].zip_prefix4)
    agm = t["age_group_map"]
    assert set(agm.age_group) == set(t["age_sex_dist"].age_group) == set(t["age_dist"].age_group)
    for col, k in [("age_group_marital", "marital_dist"), ("age_group_education", "education_dist"),
                   ("age_group_bachelors", "bachelors_dist"), ("age_group_occupation", "occupation_dist")]:
        assert set(agm[col]) == set(t[k][col]), f"{col} differs between age_group_map and {k}"
    fields = set(t["bachelors_dist"].bachelors_field)
    combos = {lv for lv in t["education_dist"].education_level if lv not in DEGREE_LEVELS}
    combos |= {f"{lv}-{f}" for lv in DEGREE_LEVELS for f in fields}
    assert combos == set(t["occupation_dist"].education_level_bachelors), "education_level_bachelors mismatch"
    assert set(t["occupation_dist"].occupation) == set(t["detailed_occupation_dist"].occupation)
    bgs = sorted(set(t["race_dist"].race_group))
    assert list(t["last_name_dist"].columns) == bgs, "name columns must equal sorted race_group values"
    for k in ["first_name_dist", "middle_name_dist"]:
        assert list(t[k].columns) == [(b, s) for b in bgs for s in SEXES], f"{k}: column order"
    for k in ["last_name_dist", "first_name_dist", "middle_name_dist"]:
        assert (t[k].sum() > 0).all(), f"{k}: empty column"
    for k, v in t.items():
        if "count" in v:
            assert v["count"].notna().all() and (v["count"] >= 0).all(), f"{k}: bad counts"
    return len(z)


def feminine_surname(name: str) -> str:
    """Feminize masculine surnames, including hard and soft adjective endings."""
    import re
    if "-" in name:
        return "-".join(feminine_surname(part) for part in name.split("-"))
    # These are not adjectives, despite the similar ending.
    if name.lower() in {"tsoy", "tsoi", "sysoy", "sysoi", "koy", "choy", "khoy", "roy"}:
        return name
    if re.search(r"(ov|ev|in|yn)$", name):
        return name + "a"
    # Belyy -> Belaya, Mozgovoy -> Mozgovaya, Gladkiy -> Gladkaya.
    if re.search(r"(yy|oy|kiy|giy|khiy|zhiy|chiy|shiy)$", name):
        return name[:-2] + "aya"
    # Siniy -> Sinyaya, Zimniy -> Zimnyaya.
    if name.endswith("niy"):
        return name[:-2] + "yaya"
    return re.sub(r"(skiy|skii|sky)$", "skaya", name)


if __name__ == "__main__":
    cases = {"Karimov": "Karimova", "Abdullayev": "Abdullayeva", "Pushkin": "Pushkina",
             "Ostrovskiy": "Ostrovskaya", "Ibraguimov": "Ibraguimova", "Tursunzoda": "Tursunzoda",
             "Belyy": "Belaya", "Mozgovoy": "Mozgovaya", "Gladkiy": "Gladkaya",
             "Siniy": "Sinyaya", "Zimniy": "Zimnyaya",
             }
    for male, female in cases.items():
        assert feminine_surname(male) == female, (male, feminine_surname(male))
    print("feminine_surname ok")
