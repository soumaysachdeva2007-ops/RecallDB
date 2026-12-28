# RecallDB — preliminary implementation status

## Objective
Predict future recall of DSA problems using a student's historical interactions, discover mistake patterns, and prioritize revision within a limited time budget.

## Demonstrable progress
- Custom Python page-based storage with separate Python vector storage.
- Reproducible synthetic histories for 80 simulated learners.
- Logistic Regression and Half-Life Regression trained on past recall events.
- Simple topic mastery tracking, lexical mistake retrieval, K-Means clustering and a time-budgeted revision planner.
- SM-2 due-date baseline and automated checks.

## Seed 42 run (synthetic data only)
The pipeline generated 5,291 records, including 4,331 later recall tests. The Python database exported all records unchanged. Chronological split at day 45: 3,422 training examples, 909 test examples.

| Model | Accuracy | Log loss | Brier | ROC-AUC |
|---|---:|---:|---:|---:|
| Constant prior | 46.42% | 0.6961 | 0.2515 | 0.5000 |
| Logistic Regression | 74.15% | 0.5055 | 0.1694 | 0.8284 |
| Half-Life Regression | 74.15% | 0.4952 | 0.1658 | 0.8347 |

These numbers measure learning on a simulator, not predictions for real students. The simulator explicitly uses a half-life equation, so HLR has a structural advantage. No claim of student learning improvement is justified.

The project runs entirely in Python; no compiler is required. The standard-library page store preserves the original binary format and supports sequential student-filtered reads.

## Remaining work
Real recall labels and independent evaluation; MiniLM replacement of the lexical vector baseline; stronger knowledge tracing; fair SM-2 scheduling comparison; incremental storage and SQL/indexing; final interface. The prototype was created with AI assistance and needs independent review and development before being represented as personal work.
