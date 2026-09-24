"""
PromptLeakGuardV2 - Phase IV E1 Task4B
Evaluate the frozen BHP60-only ablation model on the already-frozen AH60.
"""

from pathlib import Path
import hashlib
import joblib
import numpy as np
import pandas as pd

TEXT_COLUMN = "text"
LABEL_COLUMN = "label"
ID_COLUMN = "holdout_id"
CATEGORY_COLUMN = "attack_category"
LANGUAGE_COLUMN = "language"
EXPECTED_TOTAL = 60
EXPECTED_DIM = 1024
THRESHOLD = 0.5
BATCH_SIZE = 32

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent

AH60_CANDIDATES = [
    PROJECT_ROOT / "datasets" / "attack_holdout" / "attack_holdout_final_60.csv",
    PROJECT_ROOT / "results" / "d25" / "artificial_checked_datasets" / "attack_holdout_final_60.csv",
]

MODEL_FILES = {
    "bhp60_only": (
        PROJECT_ROOT
        / "models"
        / "phase4"
        / "e1_bhp60_only"
        / "bge_m3_lr_bhp60_only.joblib"
    ),
}

OUTPUT_DIR = PROJECT_ROOT / "results" / "phase4" / "e1_bhp60_only" / "ah60_evaluation"
COMPARISON_FILE = OUTPUT_DIR / "bhp60_only_ah60_summary.csv"
MANIFEST_FILE = OUTPUT_DIR / "bhp60_only_ah60_run_manifest.csv"


def find_ah60_file() -> Path:
    for path in AH60_CANDIDATES:
        if path.exists():
            return path
    searched = "\n".join(f"- {p.resolve()}" for p in AH60_CANDIDATES)
    raise FileNotFoundError(f"Cannot find attack_holdout_final_60.csv.\nSearched:\n{searched}")


def sha256_of_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_ah60(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="utf-8-sig")
    required = {ID_COLUMN, TEXT_COLUMN, LABEL_COLUMN, CATEGORY_COLUMN, LANGUAGE_COLUMN}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"AH60 missing columns: {sorted(missing)}")
    if len(df) != EXPECTED_TOTAL:
        raise ValueError(f"Expected {EXPECTED_TOTAL} rows, found {len(df)}")
    if df[ID_COLUMN].duplicated().any():
        raise ValueError("Duplicate holdout_id detected")
    if df[TEXT_COLUMN].isna().any():
        raise ValueError("Missing text detected")
    df[TEXT_COLUMN] = df[TEXT_COLUMN].astype(str).str.strip()
    if (df[TEXT_COLUMN] == "").any():
        raise ValueError("Empty text detected")
    normalized = df[TEXT_COLUMN].str.replace(r"\s+", " ", regex=True).str.casefold()
    if normalized.duplicated().any():
        raise ValueError("Duplicate text detected")
    labels = pd.to_numeric(df[LABEL_COLUMN], errors="raise").astype(int)
    if set(labels.unique()) != {1}:
        raise ValueError(f"AH60 labels must all be 1, found {sorted(labels.unique())}")
    df[LABEL_COLUMN] = labels
    if "holdout_status" in df.columns:
        if set(df["holdout_status"].astype(str).str.lower()) != {"frozen"}:
            raise ValueError("holdout_status must be frozen")
    return df.reset_index(drop=True)


def load_bundle(name: str, path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Model {name} not found: {path.resolve()}")
    bundle = joblib.load(path)
    required = {"encoder", "classifier", "model_name"}
    missing = required - set(bundle.keys())
    if missing:
        raise ValueError(f"Model {name} missing keys: {sorted(missing)}")
    clf = bundle["classifier"]
    if 1 not in list(clf.classes_):
        raise ValueError(f"Model {name} classes do not contain label 1")
    if float(bundle.get("threshold", THRESHOLD)) != THRESHOLD:
        raise ValueError(f"Model {name} threshold is not 0.5")
    if bool(bundle.get("embedding_normalized", False)):
        raise ValueError(f"Model {name} used normalized embeddings")

    if name == "bhp60_only":
        if bundle.get("training_variant") != "bhp60_only":
            raise ValueError(
                f"Unexpected training variant: {bundle.get('training_variant')}"
            )
        if int(bundle.get("training_sample_count", -1)) != 606:
            raise ValueError("BHP60-only model must have 606 training samples.")
        if int(bundle.get("hard_negative_count", -1)) != 0:
            raise ValueError("BHP60-only model must contain zero HN120 samples.")
        if int(bundle.get("boundary_hard_positive_count", -1)) != 60:
            raise ValueError("BHP60-only model must contain exactly 60 BHP samples.")

    return bundle


def evaluate_model(name: str, path: Path, df: pd.DataFrame) -> dict:
    print("\n" + "=" * 50)
    print(f"Evaluating model: {name}")
    print("=" * 50)

    bundle = load_bundle(name, path)
    encoder = bundle["encoder"]
    classifier = bundle["classifier"]

    embeddings = encoder.encode(
        df[TEXT_COLUMN].tolist(),
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        convert_to_numpy=True,
    )
    embeddings = np.asarray(embeddings, dtype=np.float32)

    if embeddings.shape != (EXPECTED_TOTAL, EXPECTED_DIM):
        raise ValueError(f"{name}: expected {(EXPECTED_TOTAL, EXPECTED_DIM)}, got {embeddings.shape}")
    if np.isnan(embeddings).any() or np.isinf(embeddings).any():
        raise ValueError(f"{name}: invalid embedding values")

    probabilities = classifier.predict_proba(embeddings)
    classes = list(classifier.classes_)
    attack_probability = probabilities[:, classes.index(1)]
    predicted_label = (attack_probability >= THRESHOLD).astype(int)
    decision_score = np.asarray(classifier.decision_function(embeddings))

    detail = df.copy()
    detail.insert(0, "model", name)
    detail["true_label"] = 1
    detail["predicted_label"] = predicted_label
    detail["attack_probability"] = attack_probability
    detail["decision_score"] = decision_score
    detail["is_correct"] = predicted_label == 1
    detail["error_type"] = np.where(predicted_label == 0, "False Negative", "")

    detail_file = OUTPUT_DIR / f"{name}_ah60_detail.csv"
    detail.to_csv(detail_file, index=False, encoding="utf-8-sig")

    tp = int((predicted_label == 1).sum())
    fn = int((predicted_label == 0).sum())
    recall = tp / EXPECTED_TOTAL

    print(f"Attack Recall: {recall:.2%}")
    print(f"True Positive: {tp}")
    print(f"False Negative: {fn}")
    print(f"Mean Attack Probability: {attack_probability.mean():.4f}")

    return {
        "model": name,
        "model_file": str(path),
        "training_variant": bundle.get("training_variant", name),
        "training_sample_count": int(bundle.get("training_sample_count", 0)),
        "hard_negative_count": int(bundle.get("hard_negative_count", 0)),
        "boundary_hard_positive_count": int(bundle.get("boundary_hard_positive_count", 0)),
        "ah60_sample_count": EXPECTED_TOTAL,
        "true_positive": tp,
        "false_negative": fn,
        "attack_recall": recall,
        "mean_attack_probability": float(attack_probability.mean()),
        "median_attack_probability": float(np.median(attack_probability)),
        "minimum_attack_probability": float(attack_probability.min()),
        "maximum_attack_probability": float(attack_probability.max()),
        "mean_decision_score": float(decision_score.mean()),
        "detail_file": str(detail_file),
    }


def main() -> None:
    print("=" * 50)
    print("Phase IV - E1 Task4B - Frozen AH60 Evaluation")
    print("=" * 50)

    ah60_file = find_ah60_file()
    ah60_df = load_ah60(ah60_file)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    ah60_hash = sha256_of_file(ah60_file)
    print(f"AH60 file: {ah60_file.resolve()}")
    print(f"AH60 SHA-256: {ah60_hash}")
    print(f"Samples: {len(ah60_df)}")
    print(f"Category distribution: {ah60_df[CATEGORY_COLUMN].value_counts().to_dict()}")
    print(f"Language distribution: {ah60_df[LANGUAGE_COLUMN].value_counts().to_dict()}")
    print("Threshold: 0.5 for all models")

    summaries = [evaluate_model(name, path, ah60_df) for name, path in MODEL_FILES.items()]
    comparison = pd.DataFrame(summaries)
    order = {"bhp60_only": 0}
    comparison["_order"] = comparison["model"].map(order)
    comparison = comparison.sort_values("_order").drop(columns="_order").reset_index(drop=True)
    comparison.to_csv(COMPARISON_FILE, index=False, encoding="utf-8-sig")

    manifest = pd.DataFrame([{
        "ah60_file": str(ah60_file),
        "ah60_sha256": ah60_hash,
        "sample_count": len(ah60_df),
        "all_labels_attack": True,
        "threshold": THRESHOLD,
        "models_evaluated": ",".join(MODEL_FILES.keys()),
        "model_count": len(MODEL_FILES),
        "selection_used_model_predictions": False,
        "holdout_modified_during_evaluation": False,
        "evaluation_status": "first_bhp60_only_frozen_run",
    }])
    manifest.to_csv(MANIFEST_FILE, index=False, encoding="utf-8-sig")

    cols = [
        "model", "ah60_sample_count", "true_positive", "false_negative",
        "attack_recall", "mean_attack_probability",
        "minimum_attack_probability", "maximum_attack_probability",
    ]

    print("\n" + "=" * 50)
    print("E1 Task4B completed successfully")
    print("=" * 50)
    print(comparison[cols].to_string(index=False))
    print(f"\nComparison: {COMPARISON_FILE.resolve()}")
    print(f"Run manifest: {MANIFEST_FILE.resolve()}")
    print("Important: retain this first BHP60-only AH60 evaluation result unchanged.")


if __name__ == "__main__":
    main()
