"""Build Russia count tables for people aged 18+ in the us_person (SDG-PGMs) schema.

Usage (from the project folder, after scraper/open_sources.py, scraper/ilostat_scraper.py and with the
Rosstat VPN-2020 xlsx files in data/raw/ru/rosstat/):
    python -m ru_person.build_ru_person_data data ru_person/data/person_data.tar

Russian meaning of the US-named fields and where each comes from:
    zipcode          -> "RU" + 2-digit OKATO region + unit number: ~2,400 municipal units (urban okrugs, municipal
                        districts/okrugs) with population by sex, VPN-2020 Tom 1 table 5; regions whose units do not
                        add up stay one unit. zip_prefix4 -> "RU" + OKATO region (85 census regions)
    age x sex        -> Tom 2 table 2: 5-year groups x sex by region, urban and rural, mixed by each unit's urban
                        share; single years from Tom 2 table 1 (national); retain only 18+, scaling the
                        15_19 group by the national share of 18-19-year-olds for each sex
    education        -> Tom 3 table 1: level x age x sex by region (people who stated a level)
    marital          -> Tom 5 table 9: status x age x sex per region (largest nationalities, used as shares)
    employment, occupation -> ILOSTAT LFS 2025: ISCO major group by education, ISCO 2-digit by sex
    bachelors_field  -> UNESCO UIS tertiary graduates by field (2019)
    race_group       -> nationality by region, Tom 5 table 1 (top 25 + Other; people who stated one)
    names            -> datacoon/russiannames (BSD-3) counts; ethnic tags pick Turkic/Arabic/Armenian/... pools
    street / unit    -> SYNTHETIC: common Russian street names, invented weights
"""
import re
import sys
from pathlib import Path

import pandas as pd

from person_tables import (DEGREE_LEVELS, SEXES, address_tables, cat, check_schema, field_shares, ilo_index,
                           labour_pool, read_tar, translit, write_tar, zipf)

GROUPS = [f"{lo}_{lo + 4}" for lo in range(0, 85, 5)] + ["85_plus"]  # Tom 2 table 2 age groups
MIN_AGE = 18
OLD = ["65_69", "70_74", "75_79", "80_84", "85_plus"]
TEN = {"15_19": "15_24", "20_24": "15_24", "25_29": "25_34", "30_34": "25_34", "35_39": "35_44", "40_44": "35_44",
       "45_49": "45_54", "50_54": "45_54", "55_59": "55_64", "60_64": "55_64"}
EDU_KEY = {g: ("70_plus" if g in OLD[1:] else g) for g in GROUPS}  # Tom 3 groups; 70+ is one band
MARITAL_KEY = {g: ("under_15" if g in GROUPS[:3] else "16_19" if g == "15_19" else EDU_KEY[g]) for g in GROUPS}  # Tom 5 groups
AGE_GROUP_MAP = {g: (MARITAL_KEY[g], EDU_KEY[g], "all", g) for g in GROUPS}
GROUP_BANDS = {g: ([] if g in GROUPS[:3] else ["5YRBANDS_YGE65"] if g in OLD else [f"5YRBANDS_Y{g.replace('_', '-')}"])
               for g in GROUPS}
GROUP_AGG_BAND = {g: ("Y15-24" if g in ("15_19", "20_24") else "Y55-64" if g in ("55_59", "60_64") else
                      "YGE65" if g in OLD else "Y25-54") for g in GROUPS if GROUP_BANDS[g]}
MARITAL = ["never_married", "married", "widowed", "divorced"]
EDU_LEVELS = ["no_education", "primary", "basic_secondary", "general_secondary",
              "specialised_secondary_vocational", "bachelors", "graduate"]
EDU_COLS = {"graduate": [3], "bachelors": [4], "general_secondary": [8, 12], "specialised_secondary_vocational": [9],
            "basic_secondary": [13], "primary": [14], "no_education": [15, 16]}  # Tom 3 table 1 columns
EDU_AGG = {"no_education": "X", "primary": "BAS", "basic_secondary": "BAS", "general_secondary": "INT",
           "specialised_secondary_vocational": "INT", "bachelors": "ADV", "graduate": "ADV"}
TOP_NATIONALITIES = 25
TURKIC = {"Tatars", "Bashkir", "Chuvashs", "Kazakhs", "Kumyks", "Azerbaijanis", "Uzbeks", "Kyrgyz",
          "Crimean Tatars", "Karachays", "Balkars", "Nogais", "Turks"}
MUSLIM_CAUCASUS = {"Chechens", "Avars", "Dargins", "Kabardins", "Ingush", "Lezgins", "Laks", "Tabasarans", "Cherkess", "Tajiks"}
NAME_TAGS = {**{g: {"tur"} for g in TURKIC}, **{g: {"arab"} for g in MUSLIM_CAUCASUS},
             "Armenians": {"arm"}, "Georgians": {"geor"}, "Germans": {"germ"}, "Jews": {"jew"}}
TAGGED_WEIGHT = 0.7  # synthetic assumption: share of names from the group's own tradition

# Editorial corrections from report.md, keyed by the transliterated spelling.
# Genadiy / Genadevich / Genadevna are deliberately retained as source variants.
FIRST_NAME_FIXES = {"Aleksanr": "Aleksandr", "Aleksand": "Aleksandr"}
FIRST_NAME_GENDER_FIXES = {"Anush": "f", "Ninel": "f"}
MIDDLE_NAME_FIXES = {"Vladimrovna": "Vladimirovna", "Nikitovich": "Nikitich", "Nikitovna": "Nikitichna"}
EXCLUDED_MIDDLE_NAMES = {"Anushovna"}

# SYNTHETIC addresses: most common Russian street names, Zipf weights; flats mostly in urban units
STREETS = ["ulitsa Lenina", "Tsentralnaya ulitsa", "Molodezhnaya ulitsa", "Shkolnaya ulitsa", "Lesnaya ulitsa",
           "Sadovaya ulitsa", "Sovetskaya ulitsa", "Novaya ulitsa", "Naberezhnaya ulitsa", "Zarechnaya ulitsa",
           "ulitsa Mira", "Polevaya ulitsa", "Lugovaya ulitsa", "Oktyabrskaya ulitsa", "Komsomolskaya ulitsa",
           "ulitsa Gagarina", "Pervomayskaya ulitsa", "ulitsa Pobedy", "Pochtovaya ulitsa", "Rabochaya ulitsa"]
FLATS = [f"kv. {n}" for n in range(1, 151)]
ADDRESSES = {"urban": (zipf(STREETS), {"": 0.2} | {f: 0.8 / len(FLATS) for f in FLATS}),
             "rural": (zipf(STREETS), {"": 0.8} | {f: 0.2 / len(FLATS) for f in FLATS})}

UNIT = re.compile(r"городской округ|муниципальный район|муниципальный округ", re.I)
WITHOUT_AO = re.compile(r"^(.*?)\s*без автономн", re.I)
TOWN = re.compile(r"\bг\.\s?([А-ЯЁ][^,()]*?)\s*$")


def norm(s):
    s = re.sub(r"\s+", " ", str(s)).replace("–", "-").replace("—", "-").strip()
    return re.sub(r"(Осетия)\s*-\s*(Алания)", r"\1 - \2", s)  # spelled both ways across tables


def num(v):
    return pd.to_numeric(v, errors="coerce")


def sheet(path, ncols):
    x = pd.read_excel(path, header=None).iloc[:, :ncols]
    x[0] = x[0].map(norm)
    return x


def census_regions(rs):
    names = sheet(rs / "Tom1_tab-4_VPN-2020.xlsx", 1)[0].iloc[5:]
    return [n for n in names if n != "nan" and not re.search(r"федеральный округ|Российская Федерация|в том числе|без автономн", n)]


def region_of(name, regions):
    """Region header row -> region name (an 'X без автономного округа' row is X itself)."""
    name = re.sub(r" - городское население$", "", name)  # Moscow, St Petersburg, Sevastopol in Tom 1 table 5
    if name in regions:
        return name
    m = WITHOUT_AO.match(name)
    return m.group(1) if m and m.group(1) in regions else None


def region_keys(regions, src):
    """Census region name -> ('RU' + OKATO2, English name), via hflabs short names and Wikidata."""
    c = src["cities"]
    okato = c.assign(o2=c.okato.str.zfill(11).str[:2]).groupby("region").o2.agg(lambda s: s.mode()[0])
    stems = {r.lower().replace("/", " ").split()[0]: o for r, o in okato.items()}
    english = src["regions"].set_index("okato2").name
    out, spare = {}, 0
    for r in regions:
        hits = [s for s in stems if s in r.lower()]
        o2 = stems[max(hits, key=len)] if hits else None
        if o2 and f"RU{o2}" not in {k for k, _ in out.values()}:
            out[r] = (f"RU{o2}", english.get(o2, translit(r)))
        else:  # no match, or an autonomous okrug sharing its parent's OKATO prefix

            spare += 1
            out[r] = (f"RUx{spare}", translit(r))
    assert len({k for k, _ in out.values()}) == len(out), "two regions got the same code"
    return out


def municipal_units(rs, regions):
    """Tom 1 table 5 -> municipal units with population by sex, urban population by sex and main town."""
    x = sheet(rs / "Tom1_tab-5_VPN-2020.xlsx", 4)
    reg_tot, reg_urban, units = {}, {}, {}
    cur, unit = None, None
    for name, tot, m, f in x.itertuples(index=False):
        tot, m, f = num(tot), num(m), num(f)
        r = region_of(name, regions)
        if r:
            cur, unit = r, None
            reg_tot[r], units[r] = (tot, m, f), []
            continue
        if "федеральный округ" in name:
            cur, unit = None, None
            continue
        if cur is None or pd.isna(tot):
            continue
        low = name.lower()
        if UNIT.search(name) and "поселени" not in low:
            short = re.split(r" - ", name)[0]
            unit = {"name": short, "total": tot, "male": m, "female": f, "town": None,
                    "urban_m": m if "городское население" in low else 0.0 if "сельское население" in low else None,
                    "urban_f": f if "городское население" in low else 0.0 if "сельское население" in low else None}
            units[cur].append(unit)
        elif name.startswith("Городское население"):
            if unit is None:
                reg_urban.setdefault(cur, (m, f))
            elif unit["urban_m"] is None:
                unit["urban_m"], unit["urban_f"] = m, f
        if unit is not None and unit["town"] is None and (t := TOWN.search(name)):
            unit["town"] = t.group(1)
    rows = []
    for r in regions:
        tot, m, f = reg_tot[r]
        u = units.get(r, [])
        um, uf = reg_urban.get(r, (0.0, 0.0))
        if u and abs(sum(v["total"] for v in u) / tot - 1) < 0.005:
            for v in u:
                share_m = um / m if m else 0  # region urban share where the unit row gave none
                rows.append(v | {"region": r, "urban_m": v["urban_m"] if v["urban_m"] is not None else v["male"] * share_m,
                                 "urban_f": v["urban_f"] if v["urban_f"] is not None else v["female"] * (uf / f if f else 0)})
        else:  # units do not add up (Moscow, St Petersburg, ...): keep the region as one unit
            rows.append({"region": r, "name": r, "total": tot, "male": m, "female": f, "town": None,
                         "urban_m": um if pd.notna(um) else m, "urban_f": uf if pd.notna(uf) else f})
    return pd.DataFrame(rows)


def age_probs(rs, regions):
    """Tom 2 table 2 -> P(age group | sex) per region and block (total / urban / rural)."""
    x = sheet(rs / "Tom2_tab2_VPN-2020.xlsx", 4)
    counts, cur, block = {}, None, None
    for name, _, m, f in x.itertuples(index=False):
        r = region_of(name, regions)
        if r:
            cur, block = r, None
            continue
        if "федеральный округ" in name or name == "Российская Федерация":
            cur = None
            continue
        block = {"Городское и сельское население": "total", "Городское население": "urban",
                 "Сельское население": "rural"}.get(name, block)
        g = re.fullmatch(r"(\d+) - (\d+)|(85) и более", name)
        if cur and block and g:
            key = f"{g.group(1)}_{g.group(2)}" if g.group(1) else "85_plus"
            counts[(cur, block, key)] = (num(m), num(f))
    probs = {}
    for r in regions:
        for b in ["total", "urban", "rural"]:
            for i, s in enumerate(["Male", "Female"]):
                v = pd.Series({g: counts.get((r, b, g), (0, 0))[i] for g in GROUPS}).fillna(0)
                probs[(r, b, s)] = v / v.sum() if v.sum() > 0 else None
    return probs


def single_ages(rs):
    """Tom 2 table 1 -> national single-year ages x sex (first block: urban + rural)."""
    x = sheet(rs / "Tom2_tab1_VPN-2020.xlsx", 4)
    rows = []
    for name, _, m, f in x.itertuples(index=False):
        if name == "Средний возраст":
            break
        age = 0 if name == "до 1" else 100 if name == "100 и более" else int(name) if name.isdigit() else None
        if age is not None:
            g = GROUPS[min(age // 5, 17)]
            rows += [{"age_group": g, "sex": "Male", "age": age, "count": int(num(m))},
                     {"age_group": g, "sex": "Female", "age": age, "count": int(num(f))}]
    return pd.DataFrame(rows)


def education_probs(rs, regions):
    """Tom 3 table 1 -> P(level | education age key, sex) per region (urban + rural block)."""
    x = sheet(rs / "Tom3_tab1_VPN-2020.xlsx", 19)
    counts, cur, sex, block_done = {}, None, None, set()
    for row in x.itertuples(index=False):
        name = row[0]
        r = region_of(name, regions)
        if r:
            cur, sex = r, None
            continue
        if "федеральный округ" in name or name == "Российская Федерация" or name in ("Городское население", "Сельское население"):
            if cur and any(k[0] == cur for k in counts):
                block_done.add(cur)  # only the first block (urban + rural; federal cities have urban only)
            cur = None if "федеральный округ" in name or name == "Российская Федерация" else cur
            continue
        if cur in block_done or cur is None:
            continue
        if name.startswith("Мужчины и женщины"):
            sex = None
        elif name.startswith("Мужчины в возрасте"):
            sex = "Male"
        elif name.startswith("Женщины в возрасте"):
            sex = "Female"
        g = re.fullmatch(r"(\d+) - (\d+)|70 и более", name)
        if sex and g:
            lo, hi = (g.group(1), g.group(2)) if g.group(1) else ("70", "plus")
            key = {"6": "5_9", "15": "15_19", "18": "15_19"}.get(lo, f"{lo}_{hi}" if hi != "plus" else "70_plus")
            vals = {lv: sum(num(row[c]) if pd.notna(num(row[c])) else 0 for c in cols) for lv, cols in EDU_COLS.items()}
            prev = counts.get((cur, sex, key), dict.fromkeys(EDU_LEVELS, 0))
            counts[(cur, sex, key)] = {lv: prev[lv] + vals[lv] for lv in EDU_LEVELS}
    out = {}
    for k, v in counts.items():
        s = sum(v.values())
        out[k] = {lv: x / s for lv, x in v.items()} if s else None
    return out


def load(data):
    ilo = lambda ind: pd.read_csv(data / f"ru/ilo_{ind}.csv")  # noqa: E731
    return {"regions": pd.read_csv(data / "ru/regions.csv", dtype={"okato2": str}),
            "cities": pd.read_csv(data / "raw/ru/hflabs_city.csv", dtype=str),
            "nat": pd.read_csv(data / "ru/rosstat_nationality_by_region.csv"), "fields": field_shares(data / "ru/uis_fields.csv"),
            "mar": pd.read_csv(data / "ru/rosstat_marital_by_region_age_sex.csv"), "rate": ilo("EMP_DWAP_SEX_AGE_RT_A"),
            "rate_edu": ilo("EMP_DWAP_SEX_AGE_EDU_RT_A"), "ocu_edu": ilo("EMP_TEMP_SEX_OCU_EDU_NB_A"),
            "oc2": ilo("EMP_TEMP_SEX_OC2_NB_A")}


def geography(data, src):
    rs = data / "raw/ru/rosstat"
    regions = census_regions(rs)
    keys = region_keys(regions, src)
    u = municipal_units(rs, regions)
    u["regkey"] = u.region.map(lambda r: keys[r][0])
    u["state"] = u.region.map(lambda r: keys[r][1])
    u["zipcode"] = u.regkey + u.groupby("regkey").cumcount().map("{:04d}".format)
    u["category"] = ((u.urban_m + u.urban_f) / u.total >= 0.5).map({True: "urban", False: "rural"})
    short = u.name.str.replace(r"(муниципальный район|муниципальный округ|городской округ|город|г\.)", "", regex=True)
    short = short.str.replace(r"[\"«»]", "", regex=True).str.strip()
    u["county"] = short.map(translit)
    u["city"] = u.town.map(lambda t: translit(t) if isinstance(t, str) else None).fillna(u.county)
    return u, regions


def age_tables(data, u, regions):
    rs = data / "raw/ru/rosstat"
    probs = age_probs(rs, regions)
    ages = single_ages(rs)
    adult_ages = ages[ages.age >= MIN_AGE].copy()
    keys = ["age_group", "sex"]
    # Use the same national within-band age distribution as the generator.
    # Do not renormalize: the municipal population must shrink to its 18+ share.
    adult_share = (adult_ages.groupby(keys)["count"].sum()
                   / ages.groupby(keys)["count"].sum()).fillna(0)
    rows = []
    for v in u.itertuples():
        for s, total, urban in [("Male", v.male, v.urban_m), ("Female", v.female, v.urban_f)]:
            first = lambda *bs: next(probs[(v.region, b, s)] for b in bs if probs[(v.region, b, s)] is not None)  # noqa: E731
            pu, pr = first("urban", "total", "rural"), first("rural", "total", "urban")  # federal cities: urban only
            counts = pu * urban + pr * (total - urban)
            rows += [{"zipcode": v.zipcode, "age_group": g, "sex": s,
                      "count": int(round(c * adult_share[(g, s)]))}
                     for g, c in counts.items() if adult_share[(g, s)] > 0]
    return pd.DataFrame(rows), adult_ages


def by_key(age_sex, col):
    df = age_sex.assign(key=age_sex.age_group.map({g: v[col] for g, v in AGE_GROUP_MAP.items()}))
    return df.groupby(["zipcode", "sex", "key"], observed=True)["count"].sum().reset_index()


def marital_table(src, u, age_sex):
    """Tom 5 table 9: marital status x age x sex per region (largest nationalities, ~86% of people; used as shares)."""
    m = src["mar"].groupby(["region", "sex", "age_group", "marital_status"])["count"].sum()
    probs = {}
    for (r, s, a), v in m.groupby(level=[0, 1, 2]):
        v = v.droplevel([0, 1, 2])
        probs[(r, s, a)] = (v / v.sum()).to_dict()
    child = dict.fromkeys(MARITAL, 0.0) | {"never_married": 1.0}
    region = u.set_index("zipcode").region
    pop = by_key(age_sex, 0)
    return pd.DataFrame([{"zipcode": r.zipcode, "sex": r.sex, "age_group_marital": r.key, "marital_status": st,
                          "count": int(round(r["count"] * p.get(st, 0.0)))}
                         for _, r in pop.iterrows()
                         for p in [child if r.key == "under_15" else probs[(region[r.zipcode], r.sex, r.key)]]
                         for st in MARITAL])


def education_table(data, u, age_sex, regions):
    probs = education_probs(data / "raw/ru/rosstat", regions)
    region = u.set_index("zipcode").region
    pop = by_key(age_sex, 1)
    rows = []
    for _, r in pop.iterrows():
        p = dict.fromkeys(EDU_LEVELS, 0.0) | {"no_education": 1.0} if r.key == "0_4" else probs.get((region[r.zipcode], r.sex, r.key))
        assert p is not None, f"no education data for {region[r.zipcode]} {r.sex} {r.key}"
        rows += [{"zipcode": r.zipcode, "sex": r.sex, "age_group_education": r.key, "education_level": lv,
                  "count": int(round(r["count"] * p[lv]))} for lv in EDU_LEVELS]
    return pd.DataFrame(rows)


def bachelors_table(src, age_sex):
    pop = age_sex.groupby(["zipcode", "sex"])["count"].sum().reset_index()
    return pd.DataFrame([{"zipcode": r.zipcode, "sex": r.sex, "age_group_bachelors": "all", "bachelors_field": f,
                          "count": int(round(r["count"] * w))}
                         for _, r in pop.iterrows() for f, w in src["fields"][r.sex].items()])


def occupation_tables(src):
    """occupation | education, age: ISCO major group (employment from male rates x education odds, group mix
    by education); detailed | occupation, sex: ISCO 2-digit by sex, women thinned to their employment rate."""
    p_emp = labour_pool(src["rate"], src["rate_edu"], GROUP_BANDS, GROUP_AGG_BAND)
    oe = src["ocu_edu"]
    oe = oe[(oe.time == oe.time.max()) & (oe.sex == "SEX_T") & oe.classif1.str.match(r"OCU_ISCO08_\d$")]
    label = dict(zip(oe.classif1, oe["classif1.label"].str.split(": ").str[-1].str.replace(r"^\d+\.\s*", "", regex=True)))
    mix = {}
    for agg in ["ADV", "INT", "BAS", "TOTAL"]:
        s = oe[oe.classif2 == f"EDU_AGGREGATE_{agg}"].set_index("classif1").obs_value
        mix[agg] = s / s.sum()
    mix["X"] = mix["TOTAL"]
    fields = list(src["fields"]["Male"].index)
    levels = [lv for lv in EDU_LEVELS if lv not in DEGREE_LEVELS] + [f"{d}-{f}" for d in DEGREE_LEVELS for f in fields]
    rows = []
    for lv in levels:
        agg = EDU_AGG[lv.split("-")[0]]
        for g in GROUPS:
            p = p_emp[(g, agg)]
            rows += [{"education_level_bachelors": lv, "age_group_occupation": g, "occupation": label[c], "count": 1e4 * p * w}
                     for c, w in mix[agg].items()]
            rows.append({"education_level_bachelors": lv, "age_group_occupation": g, "occupation": "not_in_workforce", "count": 1e4 * (1 - p)})
    occ = pd.DataFrame(rows)

    o2 = src["oc2"]
    o2 = o2[(o2.time == o2.time.max()) & o2.classif1.str.match(r"OC2_ISCO08_\d\d$")]
    r = ilo_index(src["rate"])
    k = r[("SEX_F", "AGE_5YRBANDS_YGE15")] / r[("SEX_M", "AGE_5YRBANDS_YGE15")]
    det = []
    for sex, sx, thin in [("Female", "SEX_F", k), ("Male", "SEX_M", 1.0)]:
        s = o2[o2.sex == sx]
        for code, major in label.items():
            sub = s[s.classif1.str[11] == code[-1]]
            share = sub.obs_value / sub.obs_value.sum()
            names = sub["classif1.label"].str.split(r" - ", n=1).str[-1]
            det += [{"occupation": major, "sex": sex, "detailed_occupation": n, "count": int(round(1e5 * thin * w))}
                    for n, w in zip(names, share)]
            det.append({"occupation": major, "sex": sex, "detailed_occupation": "not_in_workforce", "count": int(round(1e5 * (1 - thin)))})
        det.append({"occupation": "not_in_workforce", "sex": sex, "detailed_occupation": "not_in_workforce", "count": 100000})
    return occ, pd.DataFrame(det)


def ethnicity_tables(src, u):
    """Tom 5 table 1: nationality by region; top nationalities kept, the rest (and 'other answers') -> Other.
    Not stated / no nationality are left out, so each region's mix is that of people who declared one."""
    n = src["nat"][~src["nat"].nationality.isin(["not_stated", "no_nationality"])]
    top = n[n.nationality != "other"].groupby("nationality").total.sum().nlargest(TOP_NATIONALITIES).index
    n = n.assign(group=n.nationality.where(n.nationality.isin(top), "Other"))
    key = u.drop_duplicates("region").set_index("region").regkey
    race = (n.assign(zip_prefix4=n.region.map(key)).groupby(["zip_prefix4", "group"]).total.sum().reset_index()
            .rename(columns={"group": "race_group", "total": "count"}).assign(race_broad="all"))
    assert race.zip_prefix4.notna().all() and race.zip_prefix4.nunique() == len(key), "nationality regions not matched"
    race = race[["zip_prefix4", "race_broad", "race_group", "count"]]
    reg = u.groupby("regkey").total.sum()
    shares = race.groupby("race_group")["count"].sum()
    eth_total = pd.DataFrame({"zip_prefix4": reg.index, "ethnicity": "n/a", "count": reg.values.round().astype(int)})
    race_eth = eth_total.assign(race_broad="all")[["zip_prefix4", "ethnicity", "race_broad", "count"]]
    eth_origin = eth_total.assign(origin="not_applicable")[["zip_prefix4", "ethnicity", "origin", "count"]]
    return race, eth_total, race_eth, eth_origin, sorted(shares.index)


def name_tables(data, backgrounds):
    rn = data / "raw/ru/russiannames"
    first, mid, sur = (pd.read_parquet(rn / f"{f}.parquet").copy() for f in ["names", "midnames", "surnames"])
    # Correct source records before selecting the largest pools or matching ethnic
    # name tags. Normalize linked first names too, so surnames/patronymics keep
    # their association with a corrected first name.
    for table in (first, mid, sur):
        table["text"] = table.text.map(translit)
    first["text"] = first.text.replace(FIRST_NAME_FIXES)
    for name, gender in FIRST_NAME_GENDER_FIXES.items():
        first.loc[first.text == name, "gender"] = gender
    for table in (mid, sur):
        table["fname"] = table.fname.map(lambda v: translit(v) if isinstance(v, str) else v).replace(FIRST_NAME_FIXES)
    mid["text"] = mid.text.replace(MIDDLE_NAME_FIXES)
    mid = mid[~mid.text.isin(EXCLUDED_MIDDLE_NAMES)].copy()
    tags = lambda col: col.map(lambda v: set(v) if v is not None else set())  # noqa: E731
    first["tags"], sur["tags"] = tags(first.ethnic), tags(sur.ethnic)

    def series(df, n):
        # Merge corrected spellings before the cutoff to preserve their combined
        # weight and let the next valid name fill a vacated place in the pool.
        s = df.groupby("text")["count"].sum().nlargest(n)
        s.index.name = None
        return s / s.sum()

    def pools(tagset):
        out = {}
        own_names = set(first[first.tags.map(lambda t: bool(t & tagset))].text) if tagset else set()
        # Store only masculine surnames; RUPersonGenerator inflects female samples.
        sr = sur[sur.gender == "m"]
        own_sur = sr[sr.fname.isin(own_names) | sr.tags.map(lambda t: bool(t & tagset))] if tagset else sr.iloc[:0]
        for sex, gd in [("Female", "f"), ("Male", "m")]:
            f, md = first[first.gender == gd], mid[mid.gender == gd]
            own_f, own_m = f[f.text.isin(own_names)], md[md.fname.isin(own_names)]
            gen = {"first": series(f, 300), "mid": series(md, 300), "last": series(sr, 2000)}
            own = {"first": series(own_f, 300) if len(own_f) else None, "mid": series(own_m, 300) if len(own_m) else None,
                   "last": series(own_sur, 2000) if len(own_sur) else None}
            out[sex] = {k: gen[k] if own[k] is None else own[k].mul(TAGGED_WEIGHT).add(gen[k].mul(1 - TAGGED_WEIGHT), fill_value=0)
                        for k in gen}
        return out

    cache = {}
    per_bg = {bg: cache.setdefault(frozenset(NAME_TAGS.get(bg, set())), pools(NAME_TAGS.get(bg, set()))) for bg in backgrounds}

    def matrix(kind, by_sex):
        cols = pd.MultiIndex.from_product([backgrounds, SEXES], names=[None, "group"]) if by_sex else pd.Index(backgrounds)
        data_ = {(bg, s) if by_sex else bg: per_bg[bg][s if by_sex else "Male"][kind]
                 for bg in backgrounds for s in (SEXES if by_sex else [None])}
        m = pd.DataFrame(data_).reindex(columns=cols).fillna(0.0)
        m.index = pd.CategoricalIndex(m.index)
        return m

    return matrix("last", False), matrix("first", True), matrix("mid", True)


def build(data):
    src = load(data)
    u, regions = geography(data, src)
    age_sex, age_dist = age_tables(data, u, regions)
    total = age_sex.groupby("zipcode")["count"].sum().reset_index()
    u = u.copy()
    u["total"] = u.zipcode.map(total.set_index("zipcode")["count"])
    total["zipcode_category"] = total.zipcode.map(u.set_index("zipcode").category)
    total["zip_prefix4"] = total.zipcode.str[:4]
    race, eth_total, race_eth, eth_origin, backgrounds = ethnicity_tables(src, u)
    occ, det = occupation_tables(src)
    adult_groups = set(age_dist.age_group)
    occ = occ[occ.age_group_occupation.isin(adult_groups)].copy()
    last, first, middle = name_tables(data, backgrounds)
    streets, units = address_tables(ADDRESSES)
    agm = pd.DataFrame([(g, *v) for g, v in AGE_GROUP_MAP.items() if g in adult_groups],
                       columns=["age_group", "age_group_marital", "age_group_education", "age_group_bachelors", "age_group_occupation"])
    return {
        "total_dist": cat(total[["zipcode", "zipcode_category", "zip_prefix4", "count"]], ["zipcode", "zipcode_category", "zip_prefix4"]),
        "age_dist": cat(age_dist, ["age_group", "sex"]),
        "age_sex_dist": cat(age_sex, ["zipcode", "age_group", "sex"]),
        "city_state_dist": cat(u[["zipcode", "city", "state"]].copy(), ["zipcode", "city", "state"]),
        "county_dist": cat(u[["zipcode", "county"]].copy(), ["county"]),
        "marital_dist": cat(marital_table(src, u, age_sex), ["zipcode", "sex", "age_group_marital", "marital_status"]),
        "education_dist": cat(education_table(data, u, age_sex, regions), ["zipcode", "sex", "age_group_education", "education_level"]),
        "bachelors_dist": cat(bachelors_table(src, age_sex), ["zipcode", "sex", "age_group_bachelors", "bachelors_field"]),
        "occupation_dist": cat(occ, ["education_level_bachelors", "age_group_occupation", "occupation"]),
        "detailed_occupation_dist": cat(det, ["occupation", "sex", "detailed_occupation"]),
        "race_dist": cat(race, ["zip_prefix4", "race_broad", "race_group"]),
        "ethnicity_dist": cat(eth_origin, ["zip_prefix4", "ethnicity", "origin"]),
        "ethnicity_total_dist": cat(eth_total, ["zip_prefix4", "ethnicity"]),
        "race_ethnicity_dist": cat(race_eth, ["zip_prefix4", "ethnicity", "race_broad"]),
        "last_name_dist": last, "first_name_dist": first, "middle_name_dist": middle,
        "street_name_dist": streets, "unit_dist": units,
        "age_group_map": cat(agm, ["age_group_marital", "age_group_education", "age_group_bachelors", "age_group_occupation"]),
    }


def check(out):
    t = read_tar(out)
    n = check_schema(t)
    pop = t["age_sex_dist"]["count"].sum()
    e = t["education_dist"]
    hi = e[e.education_level.isin(DEGREE_LEVELS)]["count"].sum() / e["count"].sum()
    m = t["marital_dist"]
    married = m[m.marital_status == "married"]["count"].sum() / m["count"].sum()
    r = t["race_dist"]
    rus = r[r.race_group == "Russians"]["count"].sum() / r["count"].sum()
    assert (t["age_dist"].age >= MIN_AGE).all(), "underage people in age_dist"
    assert pop == t["total_dist"]["count"].sum(), "population totals differ"
    assert 100e6 < pop < 130e6 and 0.2 < hi < 0.4 and 0.45 < married < 0.7 and 0.78 < rus < 0.85, (pop, hi, married, rus)
    print(f"check ok: {len(t)} tables, {n} municipal units, {t['race_dist'].zip_prefix4.nunique()} regions, pop {pop:,}, "
          f"higher-ed (18+) {hi:.1%}, married (18+) {married:.1%}, Russians {rus:.1%}, "
          f"{t['occupation_dist'].occupation.nunique() - 1} ISCO groups, {t['detailed_occupation_dist'].detailed_occupation.nunique() - 1} sub-groups, "
          f"names: {len(t['first_name_dist'])} first, {len(t['last_name_dist'])} last, {len(t['middle_name_dist'])} patronymic")


if __name__ == "__main__":
    data_dir, out_path = Path(sys.argv[1]), Path(sys.argv[2])
    write_tar(build(data_dir), out_path)
    check(out_path)
