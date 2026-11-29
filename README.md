# Bank Marketing: Who Should the Bank Call?

**Answer:** call the 1,362 clients the model flags (15.1% of the list). That reaches 594 of the 1,058 subscribers in the held-out test set (56.1% recall, 43.6% precision, test F1 **0.4909**). F1 is the metric because only 11.7% of clients subscribe, so accuracy says nothing: always predicting "no" scores 88.3%.

## Problem

A team has more cases than it can deal with. Most of them do not matter and a few matter a great deal. The team can only act on some of them, or acting wrongly costs one amount and missing a real case costs far more. They have historical data, and they have asked you one question: which cases should we act on, and what do we get for it?

You are to build a classifier on a real, imbalanced table of data and turn its scores into that decision. "The model is 97% accurate" is not an answer here: on a table like this, a model that always says no can score that too. Your answer is a statement the team can act on, with a number behind it that survives a reviewer asking how you got it.

A bank's telemarketing team has far more clients than it can call. Most will not subscribe to a term deposit and a few will. Calling the wrong client costs one amount, and missing a real subscriber costs more. The team has historical campaign data and one question: **which clients should we call, and what do we get for it?**

The data is imbalanced (88.3% no, 11.7% yes), so a model that always says "no" is "88% accurate" and finds nobody. This project builds a classifier on that table and turns its scores into a call list, using a decision threshold chosen on validation data. The model is judged on precision, recall and F1 for the "yes" class.

- **Data:** [UCI Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing), `bank-full.csv`, downloaded automatically and checked against a pinned SHA-256 hash. 45,211 rows, 15 features plus the target `y`.
- **Dropped column:** `duration`. Call length is only known after the call ends, so using it would leak the outcome.
- **Split:** 60% train (27,126 rows) / 20% validation (9,042) / 20% test (9,043, with 1,058 positives), stratified, `random_state=42`. The split is identical on every run.
- **Preprocessing:** one-hot encoding, then `StandardScaler` fitted on the training rows only (41 input features). The column list, scaler statistics and threshold are saved in the checkpoint, so evaluation never refits anything.
- **Model:** MLP with one hidden layer (41 units, ReLU, dropout 0.3), Adam at lr 0.001.
- **Imbalance handling (two approaches):**
  - **Main approach: class-weighted loss.** `BCEWithLogitsLoss(pos_weight=num_no / num_yes)`, with the ratio computed from the training labels. This is what `src/train.py` runs, and the released checkpoint and every number in the Results claim use it.
  - **Second approach: data-level oversampling.** `WeightedRandomSampler` gives each training row the weight 1 / (its class count) and draws with replacement, so each epoch sees roughly balanced batches. It uses a plain `BCEWithLogitsLoss` (no `pos_weight`), so the two methods are never stacked. It is an experiment: the script saves no checkpoint and nothing from it is released. It lives in `src/second_approach.py` and uses the same model, optimiser, validation set and threshold grid.
- **Resume:** `train.py` saves `last_<name>.pt` after every epoch (model, optimiser, RNG state, loss history), written to a temporary file and then renamed. Running the same command with `--resume` continues from there (optional step 10). Ctrl+C saves safely and exits with code 130.
- **Checkpoint:** the best epoch by validation loss (epoch 65 of 100) is kept, not the last one.
- **Threshold:** chosen on validation F1 over 0.3 to 0.7. It came out at **0.60**.
- **Review limit:** I assumed the team can call about 1,500 clients. This is my choice and is not part of the dataset.


## Results

**Claim:** `test_f1` = **0.4909**, tolerance 0.006 (absolute), measured on the released checkpoint: [`best_model.pt`, release v2.0.0](https://github.com/Eba-dabada/week2/releases/download/v2.0.0/best_model.pt). CI downloads that file on every pull request, evaluates it on a CPU-only runner, and fails if the result differs from the claim by more than the tolerance.

| Model | Split | Threshold | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| Trivial (majority class) | validation | n/a | 0.883 | 0.000 | 0.000 | 0.000 |
| HistGradientBoosting (balanced) | validation | 0.50 | 0.823 | 0.359 | 0.646 | 0.461 |
| MLP + `WeightedRandomSampler` (experiment, not released) | validation | 0.60 | 0.862 | 0.430 | 0.542 | 0.479 |
| **MLP (released checkpoint)** | **test** | **0.60** | **0.864** | **0.436** | **0.561** | **0.491** |

Always predicting "no" scores 0.8830 accuracy on the test set. The MLP scores 0.8638, which is lower, so accuracy is not used to judge the model.

**Seed check (validation only, main `pos_weight` approach, same split):**

| Seed | Best epoch | Validation loss | Threshold | Validation F1 |
|---|---|---|---|---|
| 42 | 65 | 0.9734 | 0.60 | 0.4748 |
| 123 | 90 | 0.9754 | 0.70 | 0.4774 |
| 999 | 62 | 0.9780 | 0.60 | 0.4753 |

Validation F1 varies by 0.0026 across seeds (mean about 0.476). The best epoch ranges from 62 to 90 and the threshold is 0.60 or 0.70. The seed changes the weight initialisation, dropout masks and batch order, not the split. Only seed 42 is the released checkpoint. I did not score seeds 123 and 999 on the test set.

**Test confusion matrix (n = 9,043):**

| | Actual yes | Actual no |
|---|---|---|
| **Predicted yes** | 594 (TP) | 768 (FP) |
| **Predicted no** | 464 (FN) | 7,217 (TN) |

The confusion matrix shows what happened when the model's predictions were compared with the customers' actual answers.

- **True Positive (TP):** 594 customers were correctly identified as subscribers.

- **False Positive (FP):** 768 customers were selected but did not subscribe.

- **False Negative (FN)**: 464 customers subscribed, but the model failed to identify them.

- **True Negative (TN):** 7,217 customers did not subscribe and were correctly skipped.

### What the Team Gets

Call the 1,362 customers selected by the model (15.1% of the entire list).

- **594 actual subscribers:** The model successfully found 594 of the 1,058 customers who subscribed.

- **56.1% Recall:** Out of all customers who subscribed, the model found 56.1%.

- **43.6% Precision:** Out of all customers selected by the model, 43.6% actually subscribed.

- **3.7 times more likely:** The selected customers are about 3.7 times more likely to subscribe than a randomly chosen customer, compared with the original 11.7% subscription rate.

In simple terms, instead of calling everyone, the bank can focus on the 1,362 customers selected by the model. However, some selected customers will not subscribe, and some actual subscribers will still be missed.

**Cost break-even:** let V be the value of one subscriber and C the cost of one call. The model beats calling no one when V/C > about 2.3 (594V > 1,362C), and beats calling everyone when V/C < about 16.6 (464V < 7,681C). Inside that range it is the best of the three policies. This project does not know the real V/C, and these figures do not show that 0.60 is the best threshold for any particular ratio.

### Experiment Log

| # | Run | What changed and why | What happened |
|---|---|---|---|
| 1 | Smoke run (512 rows, 2 epochs) | Added `--smoke` to check the whole loop in seconds before a long run | Ran in seconds. Validation F1 was about 0.23, which means nothing for a 2-epoch model, but the loop, checkpoint and `evaluate` worked end to end |
| 2 | Full run, 100 epochs | `pos_weight` for the imbalance, dropout 0.3, Adam at lr 0.001, checkpoint kept by validation loss | Best epoch 91 (validation loss 0.9732), threshold 0.70, validation F1 0.4784. Released as v1.0.0, test F1 0.4916 |
| 3 | Threshold sweep on validation: 0.3, 0.4, 0.5, 0.6, 0.7 (part of every full run) | 0.5 is not necessarily the best cut for an imbalanced target, so I compared thresholds on validation F1 | Run 2 chose 0.70, run 5 chose 0.60. I never searched beyond 0.70 |
| 4 | Baselines: always "no" and HistGradientBoosting (balanced) | A reference point on the same split | Always "no" scores 0 F1. Gradient boosting's validation F1 is 0.461, just under the MLP's |
| 5 | Retrain, 100 epochs, same code and seed 42 | Repeat of run 2 to see whether it reproduces | Best epoch 65 (validation loss 0.9734), threshold 0.60, validation F1 0.4748. The same seed gave a different result, and I did not isolate why (my library versions changed in between, which is one possible cause) |
| 6 | Released run 5 as v2.0.0 and made it the claim | I chose to replace v1.0.0 after seeing its test score | Test F1 0.4909 against 0.4916 for v1.0.0 |
| 7 | Added `WeightedRandomSampler` as a second imbalance approach (`src/second_approach.py`) | Compare data-level oversampling with the class-weighted loss, which stays the main approach | One run, seed 42: best epoch 76, threshold 0.60, validation F1 0.4791 (precision 0.430, recall 0.542). That is 0.0017 above the best `pos_weight` seed (0.4748 to 0.4774), less than that approach's own seed spread of 0.0026, so I treat the two as about equal. Its validation loss (0.4963) is unweighted and cannot be compared with the `pos_weight` loss (about 0.973) |
| 8 | Added checkpoint resume and `test_resume.py` | Make an interrupted run recoverable and prove it | Test: a 4-epoch run, then a run interrupted during epoch 3 (last saved checkpoint is epoch 2), then resumed with `--resume`. Epoch and best epoch match, and every weight matches with `torch.allclose` |
| 9 | Three-seed run (42, 123, 999), main `pos_weight` approach | See how much the result moves with the seed, since runs 2 and 5 disagreed | Validation F1 0.4748 / 0.4774 / 0.4753. Seed 42 reproduced run 5 exactly (same epoch, loss, threshold and F1), which fits the library-version explanation in run 5 but does not prove it |


## Project Layout

```
.github/              CI workflow (downloads the released checkpoint and checks test_f1)
data/                 bank-full.csv, downloaded automatically (not committed)
runs/                 checkpoints, split.json, metrics.json, loss plots (not committed)
src/
  preprocess.py       download, SHA-256 check, load data, drop `duration`
  split.py            stratified 60/20/20 split, one-hot encoding, scaler, DataLoaders
  train.py            model, training loop, checkpoint and resume, threshold selection
  evaluate.py         scores a checkpoint once on the test set, writes metrics.json
  baseline.py         always-"no" and HistGradientBoosting baselines
  second_approach.py  WeightedRandomSampler experiment (saves no checkpoint)
  tests/
    test_checkpoint.py  best checkpoint is saved and loads back correctly
    test_crash.py       invalid target labels raise an error
    test_resume.py      interrupted run, then resume, matches the uninterrupted run
ATTRIBUTION.md        data and tool credits
LICENSE
pyproject.toml        project config and the [tool.reproduce] commands CI runs
requirements.txt      Python dependencies (install torch first, see How to Use)
```

## How to Use

Requires Python 3.12 (tested on 3.12.6, Windows). Everything runs on CPU. Run every command from the project root (the folder that contains `pyproject.toml`), with the environment active. Steps 1 to 7 are the main path. Steps 8 to 10 are optional.

### 1. Install

Requires **Python 3.12**. Check with `python --version`. If you don't have it, download it from https://www.python.org/downloads/ (on Windows, tick "Add python.exe to PATH" in the installer).

Open a terminal in the project folder, then run the commands for your system.

**Windows (PowerShell or Command Prompt)**

```bash
py -3.12 -m venv venv
venv\Scripts\activate
```

**Windows (Git Bash)**

```bash
py -3.12 -m venv venv
source venv/Scripts/activate
```

**macOS / Linux**

```bash
python3.12 -m venv venv
source venv/bin/activate
```

Then, on every system:

```bash
python -m pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

Check that it worked:

```bash
python -c "import torch; print(torch.__version__)"
```

You should see a version number with no errors. No GPU is needed. From here on, keep the environment active (you should see `(venv)` at the start of the terminal line).

### 2. Tests

```bash
python -m pytest
```

This runs 7 tests from `src/tests/`:

- `test_checkpoint.py`: the best checkpoint is saved and loads back with matching epoch and validation loss.
- `test_crash.py`: invalid target labels (a made-up label or a missing one) raise an error.
- `test_resume.py`: a 4-epoch run, a run interrupted during epoch 3, then a resumed run whose weights match the uninterrupted one.

The tests train for 2 to 4 epochs on the real data. On my CPU the whole suite took about 10 seconds once `data/bank-full.csv` was already downloaded. Allow up to about 3 minutes on a slower machine or on the first run, which also downloads the data. The three `test_resume.py` tests depend on each other and must run in order, so run the whole file rather than one test on its own.

### 3. Write the split (train / validation / test row ids)

```bash
python -m src.split --out runs/split.json
```

This writes `runs/split.json` and prints nothing. To check it:

```bash
python -c "import json; d=json.load(open('runs/split.json')); print({k: len(v) for k, v in d.items()}, set(d['train']) & set(d['test']))"
```

Expected: `{'train': 27126, 'validation': 9042, 'test': 9043} set()`.

### 4. Baselines (always "no" and gradient boosting)

```bash
python -m src.baseline
```

### 5. Smoke training run (512 rows, 2 epochs)

```bash
python -m src.train --smoke --out runs/smoke.pt
```

### 6. Full training (best epoch by validation loss, threshold chosen on validation)

```bash
python -m src.train --out runs/best_model.pt --epochs 100 --plot
```

### 7. Evaluate the released checkpoint once on the test set

```bash
mkdir -p runs
curl -L --fail -o runs/released.pt https://github.com/Eba-dabada/week2/releases/download/v2.0.0/best_model.pt
python -m src.evaluate --checkpoint runs/released.pt --metrics-out runs/metrics.json
```

- `runs/metrics.json` contains `test_f1`, which should be 0.4909 within 0.006.
- The commands CI runs are listed under `[tool.reproduce]` in `pyproject.toml`.
- Seeds are fixed. The test set is used in step 7 for the claim. The one other time a test score was printed, by `second_approach.py`, is described in Limitations.
- The checkpoint is a release asset and is not committed to the repository.
- Retraining with step 6 (default seed 42) gave the same test result as the released file on my machine (F1 0.4909, same confusion matrix). Run 2 shows that other environments can differ, so the claim applies to the released file.

### 8. Optional: seed check

Three runs, each about as long as step 6. The seed changes training randomness only. The data split is fixed.

```bash
python -m src.train --out runs/model_42.pt --seed 42
python -m src.train --out runs/model_123.pt --seed 123
python -m src.train --out runs/model_999.pt --seed 999
```

Expected validation F1: 0.4748, 0.4774, 0.4753 (see the seed table in Results).

### 9. Optional: second imbalance approach (experiment)

```bash
python -m src.second_approach
```

It takes no arguments (100 epochs, seed 42 and the model settings are fixed in the script) and saves no checkpoint. Expected: best epoch 76, threshold 0.60, validation F1 0.4791.

### 10. Optional: resume an interrupted run

Start a training run, press Ctrl+C after a few epochs, then repeat the same command with `--resume`. Use the same `--out` and the same other flags as the original run:

```bash
python -m src.train --out runs/model.pt              # press Ctrl+C partway
python -m src.train --out runs/model.pt --resume     # continues from the last finished epoch
```

Progress is read from `runs/last_model.pt`. The resumed run ends with the same output as an uninterrupted one. `test_resume.py` in step 2 checks this automatically on a 4-epoch run. If the `last_` file is not found, `--resume` starts from scratch without a warning.

## Where It Fails

- **It misses 43.9% of subscribers** (464 of 1,058 in the test set).
- **Its calls are wrong 56.4% of the time:** 768 of the 1,362 clients it flags did not subscribe.
- **Its lead over gradient boosting is small but held in all three seeds** (validation F1 0.476 mean against 0.461, with 0.0026 spread across seeds). The comparison favours the MLP: its threshold was tuned on the same validation set that scores it, while gradient boosting used a fixed 0.50. It is still one split and one gradient-boosting run, so I cannot say it is a real difference on new data.
- **Validation loss stopped improving early** (released run, seed 42). Train loss kept falling to about 0.923 by epoch 100, while validation loss stayed between about 0.973 and 0.980 from epoch 25 onwards.

### Leakage Audit

**Checked and handled**

- `duration` is only known after a call ends, so it is dropped.
- The split happens before anything is fitted. The scaler is fitted on training rows only and its statistics are saved in the checkpoint.
- The threshold and the best epoch are both chosen on validation. The test set is scored once per checkpoint, on the final model.
- The split row ids are written to JSON. Two runs give identical files, and train and test do not overlap.

**Not checked**

- I did not verify that `campaign`, `pdays`, `previous` and `poutcome` would be known when a call is planned.

## Limitations

- **Two imbalance approaches, one released.** `pos_weight` (main) is the only one with a released checkpoint, and the claim covers only that file. `WeightedRandomSampler` is an experiment. It reached validation F1 0.4791 against 0.4748 to 0.4774 for `pos_weight` across three seeds. That gap is smaller than the seed spread, and I ran the sampler with one seed, so I have not shown that either approach is better. The sampler script saves no checkpoint, has no resume and has no CI check. I did not run a no-imbalance-handling baseline, so I cannot say how much either approach helped.
- **The sampler script printed a test score.** `second_approach.py` printed test metrics at the end of its run (F1 0.4901, not released), and I saw them. I did not use that number to choose the approach, the threshold or the claim, which stays on the released `pos_weight` checkpoint (v2.0.0, test F1 0.4909). Because I saw it, the test set was not touched only in step 7 as I intended.
- **The threshold sits inside a small grid.** I searched 0.3 to 0.7. Two full runs chose 0.70, the top of the grid (run 2 and seed 123), so a higher value might have scored better.
- **The threshold maximises F1, not profit.** The dataset gives no cost for a call or value for a subscriber, so the break-even range above does not show that 0.60 is the best cut for any particular ratio.
- **The review limit is my assumption.** I assumed the team can call about 1,500 clients. The model flags 1,362.
- **I replaced the first checkpoint after seeing its test score.** I released v1.0.0 (test F1 0.4916), then retrained and released v2.0.0 (test F1 0.4909) as the claim. Because that decision came after seeing a test number, the reported test score is slightly optimistic. The gap is 0.0007, so the effect is small.
- **No per-segment analysis.** I do not know which groups the model serves badly.
- **The tolerance is a judgment call.** I chose 0.006 after trying values and checking how each one behaved. It was the best balance output for me.
## AI Use

- **Claude**
  - Tutor: explained concepts and guided me step by step through args and toml.
  - Syntax and logic review: pointed out errors in my code, which I fixed myself.
  - Wrote the boilerplate for the CI workflow.
  - Drafted and formatted this README.
- **Gemini**
  - Syntax review.
  - Explained concepts I was not familiar with.
  - Instructed to give no code.
- **Written and checked by me**
  - The training loop, the checkpoint and resume code, the `WeightedRandomSampler` option and the choice of threshold on validation.
  - The split and the evaluation script.
  - Every command was run by me, and the numbers in Results come from my runs.
  - All decisions were made by me.