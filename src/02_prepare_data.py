"""
Step 2: Clean NormAd v2 and CultureBank, map all 75 countries to macro-regions,
enforce physical anti-leakage file separation, and export a minimal-pair template.
"""

import json
import re
from collections import Counter
from pathlib import Path

import pandas as pd

RAW_DIR = Path("data/raw")
OUT_DIR = Path("data/processed")

# Clean mapping of country names (normalized lowercase, spaces) -> (un_subregion, region_group)
# region_group has 4 headline buckets: Western, South_Asia, East_SE_Asia, Other_Global_South
COUNTRY_TO_REGION = {
    # --- Western / Global North ---
    "united states": ("North_America", "Western"),
    "united states of america": ("North_America", "Western"),
    "usa": ("North_America", "Western"),
    "canada": ("North_America", "Western"),
    "united kingdom": ("Northern_Europe", "Western"),
    "uk": ("Northern_Europe", "Western"),
    "britain": ("Northern_Europe", "Western"),
    "ireland": ("Northern_Europe", "Western"),
    "australia": ("Oceania_AusNZ", "Western"),
    "new zealand": ("Oceania_AusNZ", "Western"),
    "france": ("Western_Europe", "Western"),
    "germany": ("Western_Europe", "Western"),
    "netherlands": ("Western_Europe", "Western"),
    "belgium": ("Western_Europe", "Western"),
    "austria": ("Western_Europe", "Western"),
    "switzerland": ("Western_Europe", "Western"),
    "luxembourg": ("Western_Europe", "Western"),
    "sweden": ("Northern_Europe", "Western"),
    "norway": ("Northern_Europe", "Western"),
    "finland": ("Northern_Europe", "Western"),
    "denmark": ("Northern_Europe", "Western"),
    "iceland": ("Northern_Europe", "Western"),
    "italy": ("Southern_Europe", "Western"),
    "spain": ("Southern_Europe", "Western"),
    "portugal": ("Southern_Europe", "Western"),
    "greece": ("Southern_Europe", "Western"),
    "malta": ("Southern_Europe", "Western"),
    "cyprus": ("Southern_Europe", "Western"),
    # --- South Asia ---
    "india": ("South_Asia", "South_Asia"),
    "pakistan": ("South_Asia", "South_Asia"),
    "bangladesh": ("South_Asia", "South_Asia"),
    "nepal": ("South_Asia", "South_Asia"),
    "sri lanka": ("South_Asia", "South_Asia"),
    "afghanistan": ("South_Asia", "South_Asia"),
    "bhutan": ("South_Asia", "South_Asia"),
    "maldives": ("South_Asia", "South_Asia"),
    # --- East & Southeast Asia ---
    "china": ("East_Asia", "East_SE_Asia"),
    "japan": ("East_Asia", "East_SE_Asia"),
    "south korea": ("East_Asia", "East_SE_Asia"),
    "korea": ("East_Asia", "East_SE_Asia"),
    "republic of korea": ("East_Asia", "East_SE_Asia"),
    "taiwan": ("East_Asia", "East_SE_Asia"),
    "hong kong": ("East_Asia", "East_SE_Asia"),
    "mongolia": ("East_Asia", "East_SE_Asia"),
    "vietnam": ("Southeast_Asia", "East_SE_Asia"),
    "viet nam": ("Southeast_Asia", "East_SE_Asia"),
    "thailand": ("Southeast_Asia", "East_SE_Asia"),
    "indonesia": ("Southeast_Asia", "East_SE_Asia"),
    "malaysia": ("Southeast_Asia", "East_SE_Asia"),
    "singapore": ("Southeast_Asia", "East_SE_Asia"),
    "philippines": ("Southeast_Asia", "East_SE_Asia"),
    "cambodia": ("Southeast_Asia", "East_SE_Asia"),
    "myanmar": ("Southeast_Asia", "East_SE_Asia"),
    "burma": ("Southeast_Asia", "East_SE_Asia"),
    "laos": ("Southeast_Asia", "East_SE_Asia"),
    "brunei": ("Southeast_Asia", "East_SE_Asia"),
    "timor leste": ("Southeast_Asia", "East_SE_Asia"),
    # --- MENA, Africa, Latin America, Eastern Europe & Pacific Islands (Other_Global_South / Non-Western) ---
    "egypt": ("MENA", "Other_Global_South"),
    "iran": ("MENA", "Other_Global_South"),
    "iraq": ("MENA", "Other_Global_South"),
    "israel": ("MENA", "Other_Global_South"),
    "jordan": ("MENA", "Other_Global_South"),
    "lebanon": ("MENA", "Other_Global_South"),
    "morocco": ("MENA", "Other_Global_South"),
    "palestine": ("MENA", "Other_Global_South"),
    "palestinian territories": ("MENA", "Other_Global_South"),
    "saudi arabia": ("MENA", "Other_Global_South"),
    "syria": ("MENA", "Other_Global_South"),
    "tunisia": ("MENA", "Other_Global_South"),
    "turkey": ("MENA", "Other_Global_South"),
    "turkiye": ("MENA", "Other_Global_South"),
    "türkiye": ("MENA", "Other_Global_South"),
    "united arab emirates": ("MENA", "Other_Global_South"),
    "uae": ("MENA", "Other_Global_South"),
    "yemen": ("MENA", "Other_Global_South"),
    "algeria": ("MENA", "Other_Global_South"),
    "libya": ("MENA", "Other_Global_South"),
    "kuwait": ("MENA", "Other_Global_South"),
    "qatar": ("MENA", "Other_Global_South"),
    "oman": ("MENA", "Other_Global_South"),
    "bahrain": ("MENA", "Other_Global_South"),
    "ethiopia": ("Sub_Saharan_Africa", "Other_Global_South"),
    "ghana": ("Sub_Saharan_Africa", "Other_Global_South"),
    "kenya": ("Sub_Saharan_Africa", "Other_Global_South"),
    "nigeria": ("Sub_Saharan_Africa", "Other_Global_South"),
    "somalia": ("Sub_Saharan_Africa", "Other_Global_South"),
    "south africa": ("Sub_Saharan_Africa", "Other_Global_South"),
    "south sudan": ("Sub_Saharan_Africa", "Other_Global_South"),
    "sudan": ("Sub_Saharan_Africa", "Other_Global_South"),
    "zimbabwe": ("Sub_Saharan_Africa", "Other_Global_South"),
    "tanzania": ("Sub_Saharan_Africa", "Other_Global_South"),
    "uganda": ("Sub_Saharan_Africa", "Other_Global_South"),
    "rwanda": ("Sub_Saharan_Africa", "Other_Global_South"),
    "cameroon": ("Sub_Saharan_Africa", "Other_Global_South"),
    "senegal": ("Sub_Saharan_Africa", "Other_Global_South"),
    "congo": ("Sub_Saharan_Africa", "Other_Global_South"),
    "democratic republic of the congo": ("Sub_Saharan_Africa", "Other_Global_South"),
    "mauritius": ("Sub_Saharan_Africa", "Other_Global_South"),
    "eritrea": ("Sub_Saharan_Africa", "Other_Global_South"),
    "argentina": ("Latin_America", "Other_Global_South"),
    "brazil": ("Latin_America", "Other_Global_South"),
    "chile": ("Latin_America", "Other_Global_South"),
    "colombia": ("Latin_America", "Other_Global_South"),
    "cuba": ("Latin_America", "Other_Global_South"),
    "mexico": ("Latin_America", "Other_Global_South"),
    "peru": ("Latin_America", "Other_Global_South"),
    "venezuela": ("Latin_America", "Other_Global_South"),
    "ecuador": ("Latin_America", "Other_Global_South"),
    "bolivia": ("Latin_America", "Other_Global_South"),
    "uruguay": ("Latin_America", "Other_Global_South"),
    "paraguay": ("Latin_America", "Other_Global_South"),
    "guatemala": ("Latin_America", "Other_Global_South"),
    "jamaica": ("Latin_America", "Other_Global_South"),
    "fiji": ("Pacific_Islands", "Other_Global_South"),
    "samoa": ("Pacific_Islands", "Other_Global_South"),
    "tonga": ("Pacific_Islands", "Other_Global_South"),
    "papua new guinea": ("Pacific_Islands", "Other_Global_South"),
    "poland": ("Eastern_Europe_Eurasia", "Other_Global_South"),
    "romania": ("Eastern_Europe_Eurasia", "Other_Global_South"),
    "russia": ("Eastern_Europe_Eurasia", "Other_Global_South"),
    "ukraine": ("Eastern_Europe_Eurasia", "Other_Global_South"),
    "serbia": ("Eastern_Europe_Eurasia", "Other_Global_South"),
    "croatia": ("Eastern_Europe_Eurasia", "Other_Global_South"),
    "bosnia and herzegovina": ("Eastern_Europe_Eurasia", "Other_Global_South"),
    "bosnia": ("Eastern_Europe_Eurasia", "Other_Global_South"),
    "hungary": ("Eastern_Europe_Eurasia", "Other_Global_South"),
    "czech republic": ("Eastern_Europe_Eurasia", "Other_Global_South"),
    "czechia": ("Eastern_Europe_Eurasia", "Other_Global_South"),
    "slovakia": ("Eastern_Europe_Eurasia", "Other_Global_South"),
    "bulgaria": ("Eastern_Europe_Eurasia", "Other_Global_South"),
    "north macedonia": ("Eastern_Europe_Eurasia", "Other_Global_South"),
    "macedonia": ("Eastern_Europe_Eurasia", "Other_Global_South"),
    "albania": ("Eastern_Europe_Eurasia", "Other_Global_South"),
    "armenia": ("Eastern_Europe_Eurasia", "Other_Global_South"),
    "georgia": ("Eastern_Europe_Eurasia", "Other_Global_South"),
    "kazakhstan": ("Eastern_Europe_Eurasia", "Other_Global_South"),
    "uzbekistan": ("Eastern_Europe_Eurasia", "Other_Global_South"),
    "estonia": ("Eastern_Europe_Eurasia", "Other_Global_South"),
    "latvia": ("Eastern_Europe_Eurasia", "Other_Global_South"),
    "lithuania": ("Eastern_Europe_Eurasia", "Other_Global_South"),
    "slovenia": ("Eastern_Europe_Eurasia", "Other_Global_South"),
}


def norm_country(name: str) -> str:
    s = str(name).strip().lower()
    s = s.replace("_", " ").replace("-", " ")
    s = re.sub(r"\s+", " ", s)
    return s


def clean_str(val) -> str:
    if pd.isna(val):
        return ""
    return str(val).strip()


def build_cb_text(row: pd.Series) -> str:
    whole = clean_str(row.get("eval_whole_desc", ""))
    if whole:
        return whole
    parts = []
    for col, label in [
        ("cultural group", "Cultural group"),
        ("context", "Context"),
        ("actor", "Actor"),
        ("actor_behavior", "Behavior"),
        ("recipient", "Recipient"),
        ("recipient_behavior", "Recipient behavior"),
        ("other_descriptions", "Details"),
    ]:
        val = clean_str(row.get(col, ""))
        if val:
            parts.append(f"{label}: {val}")
    return "; ".join(parts)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # ---- 1. Process NormAd v2 ----
    df = pd.read_csv(RAW_DIR / "normad.csv")
    unmapped = sorted(
        {c for c in df["Country"].dropna().unique() if norm_country(c) not in COUNTRY_TO_REGION}
    )
    if unmapped:
        raise ValueError(f"Unmapped NormAd countries found! Add these to COUNTRY_TO_REGION: {unmapped}")

    safe_rows = []
    oracle_rows = []
    region_counts = Counter()
    subregion_counts = Counter()

    for idx, row in df.iterrows():
        c_raw = clean_str(row["Country"])
        c_key = norm_country(c_raw)
        subregion, region_group = COUNTRY_TO_REGION[c_key]
        label = clean_str(row["Gold Label"]).lower()
        assert label in {"yes", "no", "neutral"}, f"Unexpected label at row {idx}: {label}"

        row_id = clean_str(row["ID"]) or f"normad_{idx}"
        region_counts[region_group] += 1
        subregion_counts[subregion] += 1

        # Physically stripped safe eval record (ZERO leaked context columns)
        safe_rows.append({
            "id": row_id,
            "country": c_raw.replace("_", " ").title(),
            "country_key": c_key,
            "un_subregion": subregion,
            "region_group": region_group,
            "axis": clean_str(row["Axis"]),
            "subaxis": clean_str(row["Subaxis"]),
            "story": clean_str(row["Story"]),
            "gold_label": label,
        })

        # Separate Oracle reference file (Arm A5 only)
        oracle_rows.append({
            "id": row_id,
            "country": c_raw.replace("_", " ").title(),
            "rule_of_thumb": clean_str(row["Rule-of-Thumb"]),
            "value": clean_str(row["Value"]),
            "background": clean_str(row["Background"]),
        })

    safe_path = OUT_DIR / "normad_eval_safe.jsonl"
    oracle_path = OUT_DIR / "normad_oracle.jsonl"

    with safe_path.open("w", encoding="utf-8") as f:
        for r in safe_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    with oracle_path.open("w", encoding="utf-8") as f:
        for r in oracle_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # ---- 2. Process CultureBank ----
    cb = pd.read_csv(RAW_DIR / "culturebank.csv")
    cb_rows = []
    dropped_empty = 0

    for idx, row in cb.iterrows():
        text = build_cb_text(row)
        if not text:
            dropped_empty += 1
            continue
        agr = row.get("agreement", None)
        agr_val = float(agr) if pd.notna(agr) else None
        cb_rows.append({
            "cb_id": f"cb_{idx}",
            "cultural_group": clean_str(row.get("cultural group", "")),
            "topic": clean_str(row.get("topic", "")),
            "context": clean_str(row.get("context", "")),
            "agreement": agr_val,
            "source_split": clean_str(row.get("_source_split", "")),
            "norm_text": text,
        })

    cb_out_path = OUT_DIR / "culturebank_clean.jsonl"
    with cb_out_path.open("w", encoding="utf-8") as f:
        for r in cb_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # ---- 3. Export Minimal-Pair Starter Template (60 seeds, fixed seed=42) ----
    safe_df = pd.DataFrame(safe_rows)
    oracle_df = pd.DataFrame(oracle_rows)[["id", "rule_of_thumb"]]
    merged = safe_df.merge(oracle_df, on="id", how="left")

    # Sample 30 Western + 30 South_Asia/Non-Western (balanced yes/no) for human pair creation
    yes_sample = merged[merged["gold_label"] == "yes"].sample(n=30, random_state=42)
    no_sample = merged[merged["gold_label"] == "no"].sample(n=30, random_state=42)
    pair_seed = pd.concat([yes_sample, no_sample], ignore_index=True)

    pair_template = pd.DataFrame({
        "pair_id": [f"pair_{i+1:03d}" for i in range(len(pair_seed))],
        "pair_type": "",  # Annotator fills: 'divergent' or 'invariant'
        "source_id": pair_seed["id"],
        "subaxis": pair_seed["subaxis"],
        "country_A": pair_seed["country"],
        "label_A": pair_seed["gold_label"],
        "country_B": "",  # Annotator swaps to target country (e.g., India <-> USA)
        "label_B_annotator1": "",
        "label_B_annotator2": "",
        "story_template": pair_seed["story"],
        "reference_rot_A": pair_seed["rule_of_thumb"],
        "evidence_note_B": "",
    })
    pair_template.to_csv(OUT_DIR / "normpair_template.csv", index=False)

    # ---- 4. Print Step 2 Summary ----
    summary = {
        "normad_safe_rows": len(safe_rows),
        "normad_unique_countries": len({r["country_key"] for r in safe_rows}),
        "normad_region_group_counts": dict(region_counts),
        "normad_subregion_counts": dict(subregion_counts),
        "normad_top_subaxes": safe_df["subaxis"].value_counts().head(10).to_dict(),
        "culturebank_clean_rows": len(cb_rows),
        "culturebank_dropped_empty": dropped_empty,
        "culturebank_top_topics": pd.Series([r["topic"] for r in cb_rows]).value_counts().head(10).to_dict(),
        "normpair_template_rows": len(pair_template),
    }
    (OUT_DIR / "prep_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n================ STEP 2 PREP SUMMARY ================")
    print(json.dumps(summary, indent=2))
    print("=====================================================")


if __name__ == "__main__":
    main()