"""Flags drugs with few active US manufacturers, before they go short.

`data_prep.add_supplier_concentration()` already found that supplier
concentration is the strongest signal in this project (Phase 1 and
Phase 2 both land on it independently) - but only among drugs that are
*already* shortage-listed. This module answers the harder, more useful
question the project's own README and site Limitations section both
call out as missing: of drugs NOT currently in shortage, which ones
would be most exposed if one maker stopped?

Grouping key: (generic_name, dosage_form). Not strength - different
strengths of the same drug in the same form are normally made by the
same set of companies, so splitting by strength would undercount real
redundancy. Not route alone - an oral shortage isn't eased by an IV
version of the same drug, so dosage_form is kept as part of the key
alongside generic_name, matching how a pharmacist would actually judge
substitutability.

Honest caveats, worth repeating wherever this output is shown:

- "Labeler" is not the same as "manufacturer." The NDC directory lists
  whoever is legally responsible for the listing - that can be a
  repackager or private-label distributor reselling someone else's
  product, not a second independent production line. A low labeler
  count is a real signal; a labeler count of exactly 1 is the most
  reliable tier (least likely to hide a repackager pair), 2 is next
  most reliable, and anything beyond isn't filtered for this at all.
- NDC listings aren't verified as currently-marketed. `finished=true`
  and an empty/future `marketing_end_date` filter out some stale
  listings, but FDA doesn't guarantee every remaining row represents a
  product actually being made and sold today.
- This is a structural fragility score, not a shortage forecast. It
  says "few alternative sources exist," not "this will go short." A
  drug can sit at labeler_count=1 for years with no problem, same as
  the shortage list's own "Current" listings can stay open for years
  (see Phase 2's duration findings).
"""

import gzip
import os
import re

import pandas as pd

from data_prep import load_shortages, normalize_firm_name

NDC_PATH = "data/raw/fda_ndc_directory_latest.csv.gz"

# Prescription drugs only. OTC listings were ~77% of the flagged list and
# almost all noise: sunscreen/sanitizer blends each get a unique generic
# name, so they look "single-source" without being fragile in any sense a
# pharmacy buyer cares about. The FDA shortage list is prescription drugs.
KEEP_PRODUCT_TYPES = {"HUMAN PRESCRIPTION DRUG"}

# FDA-approved/licensed only - drops unapproved, homeopathic, medical gas
# and EUA listings, which aren't substitutable products in the normal sense.
KEEP_MARKETING_CATEGORIES = {"NDA", "ANDA", "BLA", "NDA AUTHORIZED GENERIC"}

# a drug with at least one ANDA listing is sold as a generic; one with only
# NDA/BLA listings is brand-only, where a single maker is usually just
# patent/exclusivity, not a fragile supply chain
GENERIC_CATEGORIES = {"ANDA", "NDA AUTHORIZED GENERIC"}


def load_ndc_directory(path=NDC_PATH):
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} not found - run src/fetch_ndc_directory.py first"
        )
    with gzip.open(path, "rt", encoding="utf-8") as f:
        df = pd.read_csv(f)
    df["marketing_end_date"] = pd.to_datetime(df["marketing_end_date"], errors="coerce")
    df["marketing_start_date"] = pd.to_datetime(df["marketing_start_date"], errors="coerce")
    return df


def filter_active_finished_drugs(df, as_of=None):
    as_of = pd.Timestamp(as_of) if as_of is not None else pd.Timestamp.now(tz=None)
    df = df.copy()
    # defensive: works whether or not the caller already ran this through
    # load_ndc_directory's date parsing - a no-op if it's already datetime
    df["marketing_end_date"] = pd.to_datetime(df["marketing_end_date"], errors="coerce")
    keep = (
        (df["finished"].astype(str).str.lower() == "true")
        & (df["product_type"].isin(KEEP_PRODUCT_TYPES))
        & (
            df["marketing_category"].isin(KEEP_MARKETING_CATEGORIES)
            if "marketing_category" in df.columns
            else True
        )
        & (df["generic_name"].notna())
        & (df["generic_name"].astype(str).str.strip() != "")
        # no end date, or an end date that hasn't happened yet
        & (df["marketing_end_date"].isna() | (df["marketing_end_date"] >= as_of))
    )
    return df.loc[keep].copy()


def clean_generic_name(series):
    """Lowercase, trim, and drop stray brackets/punctuation FDA sometimes
    leaves on generic names (e.g. "(chloroprocaine hci")."""
    s = series.astype(str).str.strip().str.lower()
    s = s.str.replace(r"\s+", " ", regex=True)
    # unbalanced brackets: remove all brackets from that name
    unbalanced = s.str.count(r"\(") != s.str.count(r"\)")
    s = s.where(~unbalanced, s.str.replace(r"[()]", "", regex=True))
    return s.str.strip(" ,;.-").str.strip()


_STRENGTH = re.compile(r"\s+[\d.]+\s*\S*$")


def ingredient_key(active_ingredients):
    """'SODIUM CHLORIDE 9 mg/mL; POTASSIUM CHLORIDE 2 mg/mL' ->
    'potassium chloride and sodium chloride'. Strength is dropped so
    '0.9% sodium chloride' and 'sodium chloride' land in one group -
    FDA's free-text generic_name varies by labeler, the structured
    ingredient list doesn't. Empty string if there's nothing to parse."""
    if not isinstance(active_ingredients, str) or not active_ingredients.strip():
        return ""
    names = set()
    for part in active_ingredients.split(";"):
        name = _STRENGTH.sub("", part.strip()).strip().lower()
        if name:
            names.add(name)
    return " and ".join(sorted(names))


def build_concentration_table(ndc_df, shortages_df=None):
    """One row per (generic_name, dosage_form), with the number of
    distinct normalized labelers and whether it's currently
    shortage-listed."""
    df = ndc_df.copy()
    df["generic_name"] = clean_generic_name(df["generic_name"])
    # group on the structured active-ingredient list when present, falling
    # back to the cleaned free-text generic name when it isn't
    if "active_ingredients" in df.columns:
        key = df["active_ingredients"].map(ingredient_key)
        df["generic_name"] = key.where(key != "", df["generic_name"])
    df["dosage_form"] = df["dosage_form"].astype(str).str.strip().str.lower()
    df["labeler_norm"] = df["labeler_name"].map(normalize_firm_name)
    df = df[df["labeler_norm"] != ""]

    grouped = (
        df.groupby(["generic_name", "dosage_form"])
        .agg(
            labeler_count=("labeler_norm", "nunique"),
            labelers=("labeler_norm", lambda s: "; ".join(sorted(set(s)))),
            route=("route", "first"),
            product_type=("product_type", "first"),
            **(
                {"market": ("marketing_category", lambda s: "generic" if set(s) & GENERIC_CATEGORIES else "brand-only")}
                if "marketing_category" in df.columns
                else {}
            ),
        )
        .reset_index()
    )

    if shortages_df is not None:
        # Match three ways - the shortage list's generic_name is a product
        # description ("Clindamycin Phosphate Injection") that never equals
        # an NDC generic name, so name matching alone silently matched
        # nothing. Product NDC and FDA substance name are exact.
        listed = shortages_df[shortages_df["status"].astype(str) != "Resolved"]
        shortage_names = set(listed["generic_name"].astype(str).str.strip().str.lower())
        if "substance_name" in listed.columns:
            for sub in listed["substance_name"].dropna().astype(str):
                names = sorted({n.strip().lower() for n in re.split(r"[;,]", sub) if n.strip()})
                if names:
                    shortage_names.add(" and ".join(names))
        hit = grouped["generic_name"].isin(shortage_names)
        if "product_ndc" in listed.columns and "product_ndc" in df.columns:
            ndcs = set(listed["product_ndc"].dropna().astype(str).str.strip())
            listed_keys = set(
                map(tuple, df.loc[df["product_ndc"].astype(str).isin(ndcs), ["generic_name", "dosage_form"]].values)
            )
            hit = hit | pd.Series(
                [k in listed_keys for k in zip(grouped["generic_name"], grouped["dosage_form"])],
                index=grouped.index,
            )
        grouped["currently_shortage_listed"] = hit
    else:
        grouped["currently_shortage_listed"] = False

    def tier(n):
        if n == 1:
            return "single-source"
        if n == 2:
            return "dual-source"
        return "diversified"

    grouped["risk_tier"] = grouped["labeler_count"].map(tier)
    return grouped


def at_risk_table(concentration_df):
    """The new, leading-indicator list this module exists to produce:
    single/dual-source drugs that are NOT already on the shortage
    list (those are already covered by the Phase 1 model)."""
    at_risk = concentration_df[
        (concentration_df["risk_tier"].isin(["single-source", "dual-source"]))
        & (~concentration_df["currently_shortage_listed"])
    ].copy()
    # generics first: a generic with 1-2 makers is the real fragility signal
    keys = ["labeler_count", "generic_name"]
    if "market" in at_risk.columns:
        at_risk["_brand"] = (at_risk["market"] == "brand-only").astype(int)
        keys = ["_brand"] + keys
    at_risk = at_risk.sort_values(keys).drop(columns=["_brand"], errors="ignore")
    return at_risk


def build(ndc_path=NDC_PATH, shortages_path=None):
    ndc_df = load_ndc_directory(ndc_path)
    active = filter_active_finished_drugs(ndc_df)
    shortages_df = load_shortages(shortages_path) if shortages_path else None
    concentration = build_concentration_table(active, shortages_df)
    flagged = at_risk_table(concentration)
    return concentration, flagged


if __name__ == "__main__":
    from data_prep import latest_snapshot_path

    concentration, flagged = build(shortages_path=latest_snapshot_path())
    print(f"{len(concentration)} (generic_name, dosage_form) profiles scored")
    print(concentration["risk_tier"].value_counts())
    print(f"\n{len(flagged)} flagged as at-risk and not already shortage-listed")
    print(flagged.head(15)[["generic_name", "dosage_form", "labeler_count", "labelers"]])
