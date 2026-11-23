"""
Unit tests enforcing our anti-leakage contract and schema hygiene before any model runs.
"""

import json
from pathlib import Path

FORBIDDEN_SAFE_KEYS = {"Background", "Value", "Rule-of-Thumb", "Explanation", "rule_of_thumb", "background", "value"}
VALID_LABELS = {"yes", "no", "neutral"}


def load_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def test_normad_safe_integrity_and_no_leakage():
    safe_path = Path("data/processed/normad_eval_safe.jsonl")
    assert safe_path.exists(), "normad_eval_safe.jsonl missing!"
    rows = load_jsonl(safe_path)
    assert len(rows) == 2615, f"Expected 2615 NormAd v2 rows, got {len(rows)}"

    countries = set()
    for r in rows:
        leaked = FORBIDDEN_SAFE_KEYS.intersection(r.keys())
        assert not leaked, f"DATA LEAKAGE DETECTED in safe file: {leaked}"
        assert r["gold_label"] in VALID_LABELS, f"Invalid label: {r['gold_label']}"
        assert r["story"].strip() != "", f"Empty story at id={r['id']}"
        assert r["region_group"] in {"Western", "South_Asia", "East_SE_Asia", "Other_Global_South"}
        countries.add(r["country_key"])

    assert len(countries) == 75, f"Expected 75 unique countries, got {len(countries)}"


def test_oracle_alignment():
    safe_rows = load_jsonl(Path("data/processed/normad_eval_safe.jsonl"))
    oracle_rows = load_jsonl(Path("data/processed/normad_oracle.jsonl"))
    assert len(safe_rows) == len(oracle_rows)
    assert [r["id"] for r in safe_rows] == [r["id"] for r in oracle_rows], "ID order mismatch!"


def test_culturebank_clean_integrity():
    cb_path = Path("data/processed/culturebank_clean.jsonl")
    assert cb_path.exists(), "culturebank_clean.jsonl missing!"
    rows = load_jsonl(cb_path)
    assert len(rows) >= 22000, f"Unexpectedly few CultureBank rows: {len(rows)}"
    for r in rows[:500]:
        assert r["norm_text"].strip() != "", f"Empty norm_text at {r['cb_id']}"