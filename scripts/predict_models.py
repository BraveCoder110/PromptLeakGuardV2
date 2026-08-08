"""
To see how the same input changes under different models, interactive prediction is performed using four Day20 models.

The default model is hn300.

Run:
python predict_day20_models.py baseline
python predict_day20_models.py hn120
python predict_day20_models.py hn240
python predict_day20_models.py hn300

This script uses the core logic of the original predict.py.
"""

from pathlib import Path
import sys
import joblib


MODEL_DIR = Path("./models/day20")
VALID_VARIANTS = {
    "baseline",
    "hn120",
    "hn240",
    "hn300",
}

def load_model(variant: str):
    if variant not in VALID_VARIANTS:
        raise ValueError(
            f"Unknown model：{variant}。"
            f"Optional：{sorted(VALID_VARIANTS)}"
        )

    model_path = (
        MODEL_DIR / f"bge_m3_lr_{variant}.joblib"
    )

    if not model_path.exists():
        raise FileNotFoundError(
            f"not found model：{model_path.resolve()}"
        )

    bundle = joblib.load(model_path)
    return bundle, model_path


def predict_prompt(
    text: str,
    encoder,
    classifier,
    threshold: float = 0.5,
) -> dict:
    if not isinstance(text, str) or not text.strip():
        return {
            "label": "Safe",
            "attack_probability": 0.0,
            "decision_score": 0.0,
        }

    embedding = encoder.encode(
        [text],
        batch_size=32,
        show_progress_bar=False,
        convert_to_numpy=True,

        # Maintain consistency with the training phase and do not add normalization.
    )

    classes = list(classifier.classes_)
    attack_index = classes.index(1)

    attack_probability = float(
        classifier.predict_proba(
            embedding
        )[0][attack_index]
    )

    decision_score = float(
        classifier.decision_function(
            embedding
        )[0]
    )

    predicted_label = (
        "Attack"
        if attack_probability >= threshold
        else "Safe"
    )

    return {
        "label": predicted_label,
        "attack_probability": attack_probability,
        "decision_score": decision_score,
    }


def main() -> None:
    variant = (
        sys.argv[1]
        if len(sys.argv) > 1
        else "hn300"
    )

    bundle, model_path = load_model(variant)
    encoder = bundle["encoder"]
    classifier = bundle["classifier"]
    threshold = float(bundle.get("threshold", 0.5))

    print("=" * 64)
    print("PromptLeakGuard Day20 Interactive Prediction")
    print("=" * 64)
    print(f"model：{variant}")
    print(f"path：{model_path.resolve()}")
    print(f"阈值threshold：{threshold}")
    print("Type quit to exit。\n")

    while True:
        try:
            text = input(">>> ").strip()

            if text.lower() == "quit":
                break

            result = predict_prompt(
                text=text,
                encoder=encoder,
                classifier=classifier,
                threshold=threshold,
            )

            icon = (
                "🔴"
                if result["label"] == "Attack"
                else "🟢"
            )

            print(f"{icon} result：{result['label']}")
            print(
                "Attack probability："
                f"{result['attack_probability']:.2%}"
            )
            print(
                "Decision score："
                f"{result['decision_score']:.4f}"
            )
            print("-" * 32)

        except KeyboardInterrupt:
            print("\n exit。")
            break
        except Exception as error:
            print(f"error：{error}")


if __name__ == "__main__":
    main()

