# HDFS block-failure early warning, live

A Streamlit page that scores real Hadoop block traces: paste the log lines, see the message-template
counts the model reads, and get a failure probability before the write finishes.

**The pipeline that produced everything here:** https://github.com/Bharathpurvath/hdfs-downtime-prediction

## What this is

A 2026 rebuild of a data-science internship project at Shiash Info Solutions, "Predicting System
Downtime using Machine Learning and Log Analysis" (May-Jul 2023), redone on the public HDFS_v1
benchmark from [Loghub](https://github.com/logpai/loghub) with the code and the numbers published.

It uses no data and no results from that internship, and it is not that internship's deliverable. The
internship itself is evidenced by the company's completion certificates, not by this app.

## What runs here

- `app.py` - the page: trace picker, pasted-log box, per-template counts, verdict card, the
  probability curve as the trace arrives, a live run over the whole held-out test set, the model
  comparison table, the figures, and the caveats.
- `core.py` - the parser, the featuriser and the scoring. The parser is the same normaliser the
  training pipeline used, so a pasted trace becomes exactly the 31-number row the model was trained on.
- `artifacts/`
  - `model_early.joblib`, `model_full.joblib` - the fitted gradient-boosting models (200 iterations,
    class-weighted, `random_state=0`), retrained from the public data for this page and reproducing the
    pipeline's published test numbers exactly.
  - `lr_early.json`, `lr_full.json` - the logistic-regression models as plain coefficients, used as a
    fallback scorer if the pickled estimator cannot be unpickled on the host.
  - `test_features_early.npz`, `test_features_full.npz` - the 57,507 held-out test traces as feature
    matrices, so the page can score the full test set live without shipping the 211 MB dataset.
  - `examples.json` - 400 real test traces with their raw log text (240 normal, 160 failing).
  - `templates.csv` - the 31 kept message templates with their block counts and failure rates.
  - `repo_metrics_*.json`, `eval_*.json` - the pipeline's published metrics, and the thresholds and
    retrained metrics used here.
  - `figures/` - the pipeline's charts.

## The numbers, and what they do not mean

Test split, 57,507 traces, 1,684 failures:

| Model | Precision | Recall | F1 | False alarms |
|---|---|---|---|---|
| Gradient boosting, whole trace | 0.994 | 1.000 | 0.997 | 11 |
| Gradient boosting, first 20 lines | 0.984 | 0.825 | 0.898 | 22 |

The whole-trace result is detection, not prediction: the failure evidence is usually already in the
trace. The first-20-lines model is the honest early-warning number. The published split is random over
traces, so traces from the same job can sit in both train and test, which flatters every model here.
One system, one workload: on another system's logs the same method would need retraining, and the
honest expectation is well below 0.99.

## Run it locally

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

## Data

HDFS_v1 from [Loghub](https://github.com/logpai/loghub) (LogPAI), block-level mirror
`shawhin/HDFS_v1_blocks`. Free for research or academic work with attribution to Loghub
(Zhu et al., ISSRE 2023); the data derives from Xu et al., "Detecting Large-Scale System Problems by
Mining Console Logs", SOSP 2009.
