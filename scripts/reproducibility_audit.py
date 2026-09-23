from pathlib import Path
import sys
import platform
import importlib.metadata as metadata

import sklearn
import numpy as np
import pandas as pd
import joblib


ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = (
        ROOT
        / "models"
        / "day23"
        / "bge_m3_lr_hn120_bhp60.joblib"
)


def package_version(name):
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return "NOT INSTALLED"


print("=" * 72)
print("PromptLeakGuard - Paper Reproducibility Audit")
print("=" * 72)

# ---------------------------------------------------------------------
# 1. Runtime environment
# ---------------------------------------------------------------------

print("\n[1] Runtime environment")
print(f"Python:        {sys.version.replace(chr(10), ' ')}")
print(f"Platform:      {platform.platform()}")
print(f"Processor:     {platform.processor()}")
print(f"Machine:       {platform.machine()}")

# ---------------------------------------------------------------------
# 2. Package versions
# ---------------------------------------------------------------------

print("\n[2] Core package versions")

packages = [
    "numpy",
    "pandas",
    "scikit-learn",
    "joblib",
    "torch",
    "transformers",
    "sentence-transformers",
    "FlagEmbedding",
    "huggingface-hub",
    "datasets",
]

for pkg in packages:
    print(f"{pkg:22s}: {package_version(pkg)}")

# ---------------------------------------------------------------------
# 3. Frozen Day23 model
# ---------------------------------------------------------------------

print("\n[3] Frozen final model")

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Final model not found:\n{MODEL_PATH}"
    )

print(f"Model path: {MODEL_PATH}")

bundle = joblib.load(MODEL_PATH)

print(f"Bundle type: {type(bundle)}")

if isinstance(bundle, dict):
    print(f"Bundle keys: {sorted(bundle.keys())}")

    classifier = None

    for key in [
        "classifier",
        "model",
        "clf",
        "lr",
        "logistic_regression",
    ]:
        if key in bundle:
            candidate = bundle[key]

            if hasattr(candidate, "get_params"):
                classifier = candidate
                print(f"Classifier found under key: {key}")
                break

    if classifier is None:
        for key, value in bundle.items():
            if hasattr(value, "get_params"):
                params = value.get_params()

                if (
                        "C" in params
                        and "max_iter" in params
                        and "solver" in params
                ):
                    classifier = value
                    print(
                        f"Classifier automatically identified "
                        f"under key: {key}"
                    )
                    break
else:
    classifier = bundle if hasattr(bundle, "get_params") else None


# ---------------------------------------------------------------------
# 4. Logistic Regression parameters
# ---------------------------------------------------------------------

print("\n[4] Logistic Regression configuration")

if classifier is None:
    print(
        "WARNING: Could not automatically locate a "
        "scikit-learn classifier in the bundle."
    )
else:
    print(f"Classifier class: {classifier.__class__.__name__}")

    params = classifier.get_params()

    important_params = [
        "C",
        "penalty",
        "solver",
        "max_iter",
        "class_weight",
        "random_state",
        "fit_intercept",
        "tol",
        "dual",
        "intercept_scaling",
        "multi_class",
        "n_jobs",
        "l1_ratio",
    ]

    for name in important_params:
        if name in params:
            print(f"{name:20s}: {params[name]}")

    if hasattr(classifier, "classes_"):
        print(f"classes_:            {classifier.classes_}")

    if hasattr(classifier, "n_iter_"):
        print(f"n_iter_:             {classifier.n_iter_}")

    if hasattr(classifier, "coef_"):
        print(f"coefficient shape:   {classifier.coef_.shape}")

    if hasattr(classifier, "intercept_"):
        print(f"intercept shape:     {classifier.intercept_.shape}")


# ---------------------------------------------------------------------
# 5. Bundle metadata
# ---------------------------------------------------------------------

print("\n[5] Stored bundle metadata")

if isinstance(bundle, dict):

    interesting_terms = [
        "encoder",
        "model_name",
        "embedding",
        "normal",
        "threshold",
        "variant",
        "train",
        "batch",
        "random",
    ]

    found = False

    for key, value in bundle.items():

        key_lower = str(key).lower()

        if any(term in key_lower for term in interesting_terms):

            # Avoid dumping huge model objects
            if hasattr(value, "state_dict"):
                display = f"<{value.__class__.__name__} object>"
            else:
                text = str(value)
                display = text if len(text) <= 500 else text[:500] + "..."

            print(f"{key}: {display}")
            found = True

    if not found:
        print("No obvious metadata fields found.")

else:
    print("Bundle is not dictionary-based.")


print("\n" + "=" * 72)
print("Reproducibility audit completed.")
print("=" * 72)