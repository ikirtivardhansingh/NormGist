
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from datasets import load_dataset


RAW_DIR = Path("data/raw")
MANIFEST_PATH = Path("data/manifest.json")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "datasets": {},
    }

  
    print("Downloading akhilayerukola/NormAd ...")
    normad_ds = load_dataset("akhilayerukola/NormAd")
    normad_split = list(normad_ds.keys())[0]
    normad_df = normad_ds[normad_split].to_pandas()
    normad_path = RAW_DIR / "normad.csv"
    normad_df.to_csv(normad_path, index=False)

    manifest["datasets"]["normad"] = {
        "hf_repo": "akhilayerukola/NormAd",
        "split_used": normad_split,
        "rows": int(len(normad_df)),
        "columns": list(normad_df.columns),
        "unique_countries": int(normad_df["Country"].nunique()) if "Country" in normad_df.columns else None,
        "label_counts": (
            normad_df["Gold Label"].value_counts(dropna=False).to_dict()
            if "Gold Label" in normad_df.columns
            else {}
        ),
        "sha256": sha256_file(normad_path),
    }

    print("Downloading SALT-NLP/CultureBank ...")
    cb_ds = load_dataset("SALT-NLP/CultureBank")
    cb_frames = []
    cb_split_counts = {}
    for split_name in cb_ds.keys():
        df_part = cb_ds[split_name].to_pandas()
        df_part["_source_split"] = split_name
        cb_frames.append(df_part)
        cb_split_counts[split_name] = int(len(df_part))

    cb_df = pd.concat(cb_frames, ignore_index=True)
    cb_path = RAW_DIR / "culturebank.csv"
    cb_df.to_csv(cb_path, index=False)

    manifest["datasets"]["culturebank"] = {
        "hf_repo": "SALT-NLP/CultureBank",
        "splits": cb_split_counts,
        "total_rows": int(len(cb_df)),
        "columns": list(cb_df.columns),
        "sha256": sha256_file(cb_path),
    }

    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print("\n================ STEP 1 AUDIT SUMMARY ================")
    print(json.dumps(manifest, indent=2))
    print("\nSample CultureBank row (first 1):")
    print(cb_df.head(1).to_dict(orient="records")[0])
    print("======================================================")


if __name__ == "__main__":
    main()