# RecallDB — DSG mid-evaluation prototype

RecallDB is an experimental DSA revision assistant. It estimates the chance of successfully recalling a problem, tracks topic-level performance, analyses mistake text, and creates a revision plan under a time budget.

**Status:** runnable educational MVP. All student IDs, histories, and labels are simulated. No human retention study has been conducted. This prototype was developed with AI coding assistance; review and understand the code, and disclose assistance as required by the recruitment rules.

## Quick start (Windows / VS Code)

Prerequisites: Python 3.11+ only. No C++ compiler, CMake or native extension required.

Extract the ZIP, open the inner RecallDB folder in VS Code, then use its PowerShell terminal:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe demo.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

If Python is already set up, simply run `python -m pip install -r requirements.txt` and `python demo.py`.
Linux/macOS: use `python3 -m venv .venv` then `.venv/bin/python` instead of the Windows interpreter path.

Try another simulated learner/time budget:

```powershell
python demo.py --student 12 --budget 60
```

The driver regenerates the synthetic dataset, writes the Python database and reopens it through a fresh Database instance, builds features, fits models, writes evaluation metrics, and creates a revision plan. Running it again overwrites generated data and outputs; do not store real records in those files.

## What is implemented

| Component | Current implementation |
|---|---|
| Relational storage | Custom Python fixed-schema binary page store, CSV import/export, filtered reads, persistence across reopen |
| Python integration | Direct import of the Database class; no subprocess or language bridge |
| Synthetic data | Seeded histories for 80 learners and 24 problems spanning six DSA topics |
| Logistic Regression | Standardized features, supervised binary recall classifier |
| Half-Life Regression | Learns log2 memory half-life from features; fits Bernoulli log-loss with regularization |
| Knowledge tracking | Smoothed historical success fraction per student/topic (simple mastery proxy, not BKT/DKT) |
| Mistake retrieval | Offline TF-IDF lexical vectors, cosine Top-K search |
| Mistake clustering | K-Means on normalized TF-IDF vectors; inspect cluster contents rather than assuming labels |
| Vector storage | Separate NumPy NPZ-format file called vectors.vdb |
| SM-2 | Due-date calculation; maps simulated success to quality 4 and failure to 2 |
| Scheduler | Heuristic combining HLR forgetting risk, weak-topic weighting, and duration |
| Evaluation | Chronological train/test split; log-loss, Brier score, accuracy and ROC-AUC |

MiniLM, B+ tree indexing, SQL parsing, incremental DB insertion, and real-data evaluation are **not** implemented. TF-IDF is a lexical baseline, not a semantic transformer. The vector file is Python-managed, not a second custom paged database. SM-2 is implemented for due dates, but no causal comparison of retention outcomes between schedulers has been performed. There is no concurrency or crash recovery.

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

Synthetic mistakes -> TF-IDF -> vectors.vdb -> cosine search + K-Means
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
- data/vectors.vdb: saved TF-IDF arrays and IDs.
- outputs/metrics.json: computed synthetic held-out scores.
- outputs/demo_report.json: plan, dataset counts and example mistake retrieval.
- outputs/mistake_clusters.csv: mistake notes with K-Means cluster assignments.
- outputs/models.joblib / tfidf.joblib: regenerated when running the demo. Only load trusted locally generated model files.

## What to improve next

1. Review each module and reproduce the demo locally. Explain the generator, features and metrics independently.
2. Add individual live attempt/revision logging and a paged record append operation.
3. Collect consented real recall-test data or use an appropriate educational dataset; evaluate domain transfer and user-held-out performance.
4. Compare scheduling policies fairly using a simulation or controlled equal-budget retention study.
5. Swap TF-IDF for MiniLM embeddings; manually evaluate semantic retrieval and cluster quality.
6. Add index/query support, richer vector storage and more query operations only after the ML pipeline is sound.

## Mid-evaluation demo

Run `python demo.py`. Show the round-trip check, metrics JSON, mistake clusters, and personalized schedule. Explain that this is the initial, synthetic-data version and that custom storage is a supporting component, not the ML research contribution.
