# RecallDB 42–58% experiment

This standalone Python experiment replays dated reviews. It leaves the live website, demo planner, and original database untouched. No external data or keys are required.

## Run in VS Code on Windows
Open the repository root and run in PowerShell. You can skip the first two commands in a prepared environment.

    python -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt
    .\.venv\Scripts\python.exe -m unittest discover -s tests -v
    .\.venv\Scripts\python.exe benchmark_hybrid.py

The benchmark regenerates the synthetic data and overwrites the four reports in hybrid_results/. Tested with Python 3.12, scikit-learn 1.8.0, pandas 2.2.3, NumPy 2.3.5 and SciPy 1.17.0. Numeric results can vary slightly by version.

## Decision rule
- Train the original HLR on the 3,422 seed 42 reviews before day 45. If its raw probability lies outside the inclusive interval [0.42, 0.58], return that value unchanged.
- Inside the interval use a second logistic regression classifier with new inputs. Both classifiers use a 0.50 success cutoff for accuracy. The router does not use rounded display values.
- The new classifier uses initial difficulty, solve minutes, hints, confidence, log days elapsed, prior successes and prior misses. It adds four averages over the student's earlier initial solves in this topic and a measure of prior performance relative to expectations.
- For that last input, a reference logistic model uses the first seven inputs. Sum (observed outcome minus reference probability) over previous days in this topic and divide by (number of earlier reviews + 5). The five neutral observations reduce extreme values for short histories. This captures whether past results were stronger or weaker than expected given the task.
- Fit the reference and specialist on all pre-cutoff rows. Training residuals use a reference fitted on that same training period. Only earlier dates contribute to each history. At evaluation all weights are fixed. A test review can inform subsequent days after its outcome becomes known. Use the complete dated history for Hybrid.replay, including initial attempts. This replay assumes positive day gaps and the bundled simulator's schema.

## Results
| Evaluation | Reviews | HLR correct | Hybrid correct | HLR accuracy | Hybrid accuracy |
|---|---:|---:|---:|---:|---:|
| Original, in band | 168 | 88 | 94 | 52.38% | 55.95% |
| Original, all | 909 | 674 | 680 | 74.15% | 74.81% |
| Fresh, in band | 8,029 | 4,311 | 4,431 | 53.69% | 55.19% |
| Fresh, all | 47,147 | 34,809 | 34,929 | 73.83% | 74.09% |

Seed 42 had already been inspected. Development used seeds 53–62 to compare feature sets and training windows. The full training window gave better in-band accuracy on these development simulations than training only on borderline cases. Final evaluation used 50 new simulated cohorts (seeds 1000–1049) from the same simulator, each scored from day 45. Both models see identical information cutoffs. The gain is conditional on this generator and fixed training set. It does not establish real student performance or improved retention.

- hybrid_results/original_predictions.csv gives the paired predictions for each original test review.
- hybrid_results/metrics.csv compares accuracy, log loss, Brier score and ROC-AUC.
- hybrid_results/per_seed.csv gives each fresh simulation separately.
- hybrid_results/intervals.txt gives 95% bootstrap intervals for the accuracy difference by resampling whole simulations together for both methods 10,000 times.

## Integration limits
The entry point is benchmark_hybrid.py and the model lives in recall/hybrid.py. Use Hybrid().fit(training_events).replay(full_event_log) for labeled historical evaluation. The static site currently keeps counters and the last attempt day. Reconstructing the residual requires dated reviews or an equivalent running summary. The next step for the browser is to persist that history, export the extra coefficients and verify Python/JavaScript parity. Keep HLR as the fallback for incomplete histories. A hard switch can introduce jumps at 42% and 58%, so check continuity before using these scores to rank revision plans.
