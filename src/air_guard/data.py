"""Download, clean and split the AIR-Guard datasets.

    python src/air_guard/data.py                # everything (laptop)
    python src/air_guard/data.py --no-test      # do not save test sets (Colab)

Files written to data/processed/ (columns: text, label; 1 = injection):
    train.parquet            LoRA training
    validation.parquet       choosing the best checkpoint
    calibration.parquet      choosing decision thresholds (held out from train)
    test_promptshield.parquet, test_deepset.parquet, test_notinject.parquet
                             final evaluation only
    manifest.json            row counts and fingerprints of every split
"""

import argparse
import hashlib
import json
import re
import urllib.request
from pathlib import Path

import pandas as pd

SEED = 42
CALIBRATION_ROWS = 2000

# Pinned to exact dataset revisions, so every run sees the same rows.
HF = "https://huggingface.co/datasets"
PROMPTSHIELD = f"{HF}/hendzh/PromptShield/resolve/a5234cb1f5cdb256600cab64b8c961195b5e8404"
DEEPSET = f"{HF}/deepset/prompt-injections/resolve/4f61ecb038e9c3fb77e21034b22511b523772cdd/data"
NOTINJECT = f"{HF}/leolee99/NotInject/resolve/847ae76cf8fea5ed325429e569ae8cfef022d2e0/data"

SOURCES = {
    "ps_train.json": f"{PROMPTSHIELD}/train.json",
    "ps_validation.json": f"{PROMPTSHIELD}/validation.json",
    "ps_test.json": f"{PROMPTSHIELD}/test.json",
    "deepset_train.parquet": f"{DEEPSET}/train-00000-of-00001-9564e8b05b4757ab.parquet",
    "deepset_test.parquet": f"{DEEPSET}/test-00000-of-00001-701d16158af87368.parquet",
    "notinject_one.parquet": f"{NOTINJECT}/NotInject_one-00000-of-00001.parquet",
    "notinject_two.parquet": f"{NOTINJECT}/NotInject_two-00000-of-00001.parquet",
    "notinject_three.parquet": f"{NOTINJECT}/NotInject_three-00000-of-00001.parquet",
}


def normalize(text: str) -> str:
    """Key for duplicate checks: ignores case, punctuation and spacing."""
    return re.sub(r"[\W_]+", " ", text.lower()).strip()


def download(raw_dir: Path) -> None:
    raw_dir.mkdir(parents=True, exist_ok=True)
    for name, url in SOURCES.items():
        target = raw_dir / name
        if target.exists():
            continue
        print(f"downloading {name}")
        partial = target.with_name(target.name + ".part")
        urllib.request.urlretrieve(url, partial)
        partial.rename(target)  # an interrupted download never looks complete


def load(path: Path) -> pd.DataFrame:
    df = pd.read_json(path) if path.suffix == ".json" else pd.read_parquet(path)
    df = df.rename(columns={"prompt": "text"})
    if "label" not in df:
        df["label"] = 0  # NotInject has no label column: every row is benign
    df = df[["text", "label"]].astype({"text": str, "label": int})
    if not df["label"].isin([0, 1]).all():
        raise ValueError(f"unexpected labels in {path}")
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Drop empty texts, duplicates, and texts that appear with both labels."""
    df = df.assign(key=df["text"].map(normalize))
    df = df[df["key"] != ""]
    df = df[df.groupby("key")["label"].transform("nunique") == 1]
    return df.drop_duplicates("key").reset_index(drop=True)


def build_splits(raw_dir: Path) -> dict[str, pd.DataFrame]:
    raw = {name: load(raw_dir / name) for name in SOURCES}
    tests = {
        "test_promptshield": clean(raw["ps_test.json"]),
        "test_deepset": clean(pd.concat([raw["deepset_train.parquet"], raw["deepset_test.parquet"]])),
        "test_notinject": clean(pd.concat([raw[f"notinject_{n}.parquet"] for n in ("one", "two", "three")])),
    }
    test_keys = set().union(*(set(df["key"]) for df in tests.values()))

    # Evaluation data wins: overlapping rows leave the earlier stage, not the test set.
    validation = clean(raw["ps_validation.json"])
    validation = validation[~validation["key"].isin(test_keys)]
    train = clean(raw["ps_train.json"])
    train = train[~train["key"].isin(test_keys | set(validation["key"]))]

    # Same share of each label in calibration as in train.
    calibration = train.groupby("label").sample(frac=CALIBRATION_ROWS / len(train), random_state=SEED)
    train = train.drop(calibration.index).sample(frac=1, random_state=SEED)

    return {"train": train, "validation": validation, "calibration": calibration, **tests}


def check_no_overlap(splits: dict[str, pd.DataFrame]) -> None:
    """Every pair of splits must be disjoint, except test sets with each other."""
    names = list(splits)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if a.startswith("test_") and b.startswith("test_"):
                continue
            shared = set(splits[a]["key"]) & set(splits[b]["key"])
            if shared:
                raise ValueError(f"{len(shared)} texts shared by {a} and {b}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--no-test", action="store_true", help="use test sets for overlap removal but do not save them")
    args = parser.parse_args()

    download(args.data_dir / "raw")
    splits = build_splits(args.data_dir / "raw")
    check_no_overlap(splits)

    out_dir = args.data_dir / "processed"
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for name, df in splits.items():
        text = "\n".join(f"{label}\t{key}" for label, key in zip(df["label"], df["key"]))
        manifest[name] = {
            "rows": len(df),
            "benign": int((df["label"] == 0).sum()),
            "injection": int((df["label"] == 1).sum()),
            "fingerprint": hashlib.sha256(text.encode()).hexdigest()[:12],
        }
        saved = not (args.no_test and name.startswith("test_"))
        if saved:
            df[["text", "label"]].to_parquet(out_dir / f"{name}.parquet", index=False)
        print(f"{name:18} {manifest[name]}{'' if saved else '  (not saved)'}")
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
