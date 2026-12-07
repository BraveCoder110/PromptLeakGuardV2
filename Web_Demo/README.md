# PromptLeakGuard — Simple Web Demo (model bundle fix)

This local Gradio web page uses your existing BGE-M3 + Logistic Regression `.joblib` models. **No model retraining is needed.** The new app supports both bare sklearn classifiers and dictionary model bundles such as `{"model": classifier, "metadata": ...}`.

## 1. Run

Open a terminal in PyCharm:

```powershell
cd "~/PromptLeakGuardV2"
python -m pip install -r Web_Demo/requirements.txt
python ./Web_Demo/app.py
```

Open **http://127.0.0.1:7860** .

## 2. Buttons and possible outputs

| Control | Action | Possible output |
|---|---|---|
| **Safe example** | Fill the input with a normal translation request. | Text appears; no prediction yet. |
| **Attack example** | Fill the input with an instruction-override example. | Text appears; no prediction yet. |
| **Model** | Choose a saved LR model. | e.g. `HN120 LR` or `Final HN120+BHP60 LR`. |
| **Detect** | Run the selected model on your text. | `Safe` or `Attack`, attack probability, one result row. |
| **Compare 3 models** | Run Day20 Baseline, HN120 and Final HN120+BHP60. | Three results rows, regardless of the Model dropdown. |
| **Clear** | Clear input and results. | Blank text and output. |

**Interpretation:** `Attack score >= 50%` is labeled **Attack**; otherwise **Safe**. A `Provisional` status means training-time normalization has not yet been verified, so do not cite live predictions as validated research metrics. Example model predictions can be wrong.


## 3. Important prediction consistency check

The app uses **raw BGE-M3 embeddings provisionally**. This fixes loading, but it does not prove that this preprocessing matches every historical model. The app's `MODELS` dictionary lets you set the second item to `raw` or `normalized` **only after verifying the original training configuration**. Then restart the app and compare sample predictions against saved research outputs.

If first launch needs BGE-M3 weights, internet access may be required. You can set `PLG_ENCODER_PATH` to a local BGE-M3 directory. The app runs on CPU and listens only on `127.0.0.1` by default.
