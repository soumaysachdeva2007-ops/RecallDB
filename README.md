# RecallDB

A DSA revision planner that estimates recall risk and builds a queue within a time budget. Run **python serve.py** in the project folder. This opens the local demo at http://127.0.0.1:8000/#mistakes using Python’s standard library. Opening index.html directly cannot load the encoder. All assets use relative paths, so the app also works under a GitHub Pages project URL.

[Open the live demo](https://recalldb.soumays.site/)

## MiniLM mistake search

The web demo includes the model and runtime. Keep all three model.onnx.part files together in assets/encoder. Python and the browser join them automatically. No API key or external model request is needed. Search loads about 34 MB on first use, so use a browser that supports WebAssembly SIMD. The other tabs do not load the encoder. The launcher serves the project folder over loopback. Stop it with Ctrl+C. As with any static site, keep private files out of this directory.

Try “I keep revisiting nodes in my graph”. The browser tokenizes the query locally and runs the same quantized MiniLM model used in Python. Cosine similarity ranks five positive matches at most. These are relative similarities, not calibrated probabilities. K-Means cluster IDs are descriptive and never filter search results. The Python index retains every event and supports student filtering. The website contains the 18 distinct simulated descriptions only. The browser does not index personal notes.

After installing requirements, run **python evaluate_search.py** to reproduce outputs/search_check.csv. One hand-written query per description gives MiniLM 12/18 first-place and 16/18 top-three hits, versus 10/18 and 14/18 for TF-IDF. Five ambiguous prompts were revised after an initial run. This small development check is not a held-out study or a recall accuracy result. Rank 0 indicates no positive match for the expected description. Different runtimes can produce slightly different quantized scores. See THIRD_PARTY.md for the bundled model and dependencies.

The current release changes mistake retrieval and clustering only. The existing offline 42–58% hybrid benchmark is retained separately.

## Seed 42 run (synthetic data only)
The pipeline generated 5,291 records, including 4,331 later recall tests. The Python database exported all records unchanged. Chronological split at day 45: 3,422 training examples, 909 test examples.

| Model | Accuracy | Log loss | Brier | ROC-AUC |
|---|---:|---:|---:|---:|
| Constant prior | 46.42% | 0.6961 | 0.2515 | 0.5000 |
| Logistic Regression | 74.15% | 0.5055 | 0.1694 | 0.8284 |
| Half-Life Regression | 74.15% | 0.4952 | 0.1658 | 0.8347 |

These numbers measure learning on a simulator, not predictions for real students. The simulator explicitly uses a half-life equation, so HLR has a structural advantage. No claim of student learning improvement is justified.

## Hybrid recall experiment

Run `python benchmark_hybrid.py` to compare HLR with a logistic classifier that uses additional topic history when HLR predicts 42–58% recall. On 50 new simulated cohorts, accuracy in this range rose from 53.69% to 55.19%. The website still uses HLR for scheduling. See [the experiment guide](HYBRID.md) and [evaluation results](hybrid_results/metrics.csv).

## Use the app

- Select Student 01 and 45 minutes to reproduce the demo. The expected queue contains Coin Change, Graph BFS, Longest Subsequence and Tree Diameter, totalling 39 minutes. Try another budget or one of 80 profiles.
- Expand a problem to compare recall estimates and inspect the forgetting curve. Save plan downloads a text file.
- Choose **My practice · local** and log a solved problem. Expand it to record a review. Each Recalled or Missed click counts once. The planner uses full UTC calendar days. Only the latest attempt day and aggregate review counts are kept.
- Personal practice data stays in local storage for this browser and origin. Other devices, private sessions and different domains do not share it. Other pages on the same origin can access that storage. Clearing site data removes the records. Use the hosted URL for consistent persistence. Avoid sensitive information.
- Mistake search ranks distinct simulated descriptions by MiniLM cosine similarity and shows K-Means clusters. Models shows the time-split results.

## What runs where

The browser runs the exported Half-Life Regression and Logistic Regression coefficients and planner locally. It needs no Python server, API key, or installation. The public model uses synthetic data only. The simulator favours HLR. The results do not demonstrate real-world effectiveness. Personal entries update inputs without retraining the models.

The included Python project handles training, custom paged storage, full mistake retrieval and tests. 

## Run the Python project

Use Python 3.11 or later. On Windows, run these commands in PowerShell from this directory with Python installed.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe demo.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe export_web.py
```

The demo regenerates data/ and outputs/ including the local joblib file. The exporter independently regenerates assets/model.js from seed 42. Commit the updated browser assets to publish changes. Keep real student data out of this public repository.

On Linux or macOS, use `python3 -m venv .venv` and `.venv/bin/python` in place of the Windows interpreter path. To try another profile, pass `--student 12 --budget 60` to `demo.py`.

## How the pipeline works

```text
Synthetic learning history -> Python 4 KB store -> reopened CSV export
                               |
                               v
                       Python historical features
                               |
                   Logistic Regression + HLR
                               |
                 mastery + risk + time-budget planner
                               |
                       revision suggestions

Synthetic mistakes -> MiniLM (384 dimensions) -> vectors.vdb -> cosine search + K-Means
```

### Storage format

The first 4096-byte page contains magic RDB1 (bytes 0-3), record count (bytes 4-7), and record size (bytes 8-11). Every later page holds up to 102 fixed-size records of 40 bytes each; the remaining bytes are zero padding. Each record has ten unsigned little-endian 32-bit integers in the CSV column order. The Python importer validates the schema and writes pages to a temporary file before atomically replacing the snapshot; the reader validates the header, file length and record ranges. The import/export interface is a bulk snapshot, not a full SQL database or append-safe transaction system.

### Direct Python database usage

```python
from recall.database import Database

db = Database("data/attempts.rdb")
# Read only the requested student (sequential filter, not an index).
for row in db.read_records(student_id=1):
    print(row)
# Export a filtered table.
db.export_csv("data/student_1.csv", student_id=1)
```

The database uses only Python's standard library (struct, csv, pathlib, tempfile and os). No SQLite backend is used. It preserves the previous RDB1 page format so the old database snapshot is compatible. This is an educational fixed-schema store rather than a general relational DBMS.

### Synthetic data and ML

Each simulated learner studies 12 randomly chosen problems. The first event (review_no=0) records original study metadata and is excluded from ML labels. Later events sample binary recall from a simulated forgetting curve with hidden aptitude, difficulty, confidence, hints and previous outcomes. The generator repeats with a deterministic seed. All mistakes are simulated strings.

The model predicts whether a review will succeed. Its features are difficulty, initial solve duration, hints, confidence, elapsed days, previous successes/failures, and a topic mastery proxy (successes+1)/(successes+failures+2). Only previous outcomes are used; same-day outcomes are withheld from other same-day mastery features. Event day 45 separates earlier training records from later test records for seed 42. This measures forecasting on simulated histories of existing learners, not generalization to entirely new students.

HLR uses p = 2^(-t/h), where h = 2^(w dot x + b). Logistic Regression supplies a comparison. The constant baseline predicts the training set positive rate. HLR is favored in the simulator by construction; results don't establish real-world effectiveness.

The planner uses risk = 1 - HLR recall probability and priority = risk * (2 - mastery) / minutes. It greedily accepts tasks if they fit the remaining time. It uses half of initial solving duration, clipped to 5–30 minutes, as a rough estimate. This is not an optimal scheduling algorithm. Each plan is for a simulated student, seven days after the final dataset event, using fitted models and the latest known history.

### Outputs

- data/synthetic_events.csv: raw simulated attempt/review events.
- data/synthetic_mistakes.csv: simulated mistake notes.
- data/attempts.rdb: persistent custom Python record file.
- data/retrieved_events.csv: exported DB records, verified equal to input.
- data/training_features.csv: historical features and labels.
- data/vectors.vdb: normalized MiniLM embeddings, cluster labels and IDs.
- outputs/metrics.json: computed synthetic held-out scores.
- outputs/demo_report.json: plan, dataset counts and example mistake retrieval.
- outputs/mistake_clusters.csv: mistake notes with K-Means cluster assignments.
- outputs/models.joblib: regenerated when running the demo. Only load trusted locally generated model files.

## What to improve next

1. Review each module and reproduce the demo locally. Explain the generator, features and metrics independently.
2. Add individual live attempt/revision logging and a paged record append operation.
3. Collect consented real recall-test data or use an appropriate educational dataset; evaluate domain transfer and user-held-out performance.
4. Compare scheduling policies fairly using a simulation or controlled equal-budget retention study.
5. Evaluate MiniLM retrieval and cluster quality with independent student queries.
6. Add index/query support, richer vector storage and more query operations only after the ML pipeline is sound.

## Development

The prototype was developed with AI coding assistance. The data is simulated, and the models have not been validated on real students.

