"""Live demo: can a Hadoop block write be flagged as failing before it finishes?

Streamlit Community Cloud entry point. All model code lives in core.py; this file is UI.
"""
from __future__ import annotations

import html
import json
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import core

ART = Path(__file__).resolve().parent / "artifacts"

st.set_page_config(
    page_title="HDFS block-failure early warning",
    page_icon="▪",
    layout="wide",
    initial_sidebar_state="collapsed",
)

CSS = """
<style>
:root {
  --ink: #16202b; --muted: #5d6b7a; --line: #dfe5ec; --card: #ffffff;
  --accent: #0f6e63; --alert: #a8341f; --ok: #0f6e63; --bg: #f7f9fb;
}
html, body, [class*="css"] { font-family: ui-sans-serif, -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; }
.block-container { padding-top: 4.4rem; padding-bottom: 3rem; max-width: 1120px; }
h1, h2, h3 { color: var(--ink); letter-spacing: -0.01em; }
p, li, div { color: var(--ink); }
.hero { border-bottom: 1px solid var(--line); padding-bottom: 1.1rem; margin-bottom: 1.2rem; }
.kicker { font-size: 0.78rem; letter-spacing: 0.09em; text-transform: uppercase; color: var(--accent); font-weight: 600; }
.hero h1 { font-size: 2.05rem; line-height: 1.18; margin: 0.45rem 0 0.55rem 0; font-weight: 650; }
.hero .sub { font-size: 1.02rem; color: var(--muted); max-width: 46rem; margin: 0; }
.note { background: #fffdf5; border: 1px solid #ecdfb6; border-left: 4px solid #c9a227; border-radius: 8px; padding: 0.9rem 1.1rem; font-size: 0.92rem; color: #3f3a2a; }
.note b { color: #2f2b1f; }
.section { margin-top: 2.4rem; }
.section .num { font-size: 0.78rem; letter-spacing: 0.09em; text-transform: uppercase; color: var(--muted); font-weight: 600; }
.section h2 { font-size: 1.4rem; margin: 0.15rem 0 0.5rem 0; font-weight: 620; }
.verdict { border-radius: 10px; padding: 1.1rem 1.2rem; color: #fff; }
.verdict.alert { background: linear-gradient(160deg, #b23b23, #8d2a17); }
.verdict.clear { background: linear-gradient(160deg, #12766a, #0b5a51); }
.verdict .vlabel { font-size: 0.78rem; letter-spacing: 0.12em; text-transform: uppercase; opacity: 0.85; font-weight: 600; }
.verdict .vprob { font-size: 2.7rem; font-weight: 650; line-height: 1.05; margin: 0.15rem 0 0.1rem 0; }
.verdict .vsub { font-size: 0.86rem; opacity: 0.9; }
.verdict .vnote { font-size: 0.92rem; margin-top: 0.65rem; padding-top: 0.6rem; border-top: 1px solid rgba(255,255,255,0.25); }
.mono { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.84rem; }
.two { display: flex; gap: 1.6rem; flex-wrap: wrap; }
.two > div { flex: 1 1 320px; }
.small { font-size: 0.86rem; color: var(--muted); }
.tag { display: inline-block; font-size: 0.74rem; letter-spacing: 0.06em; text-transform: uppercase; color: var(--accent); border: 1px solid #cfe3df; background: #f0f7f5; border-radius: 999px; padding: 0.12rem 0.6rem; margin-right: 0.35rem; }
figure { margin: 0; }
.logbox { background: #f7f9fb; border: 1px solid var(--line); border-radius: 8px; padding: 0.8rem 0.95rem; max-height: 330px; overflow: auto; }
.logbox pre { margin: 0; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.78rem; line-height: 1.5; white-space: pre-wrap; word-break: break-word; color: #26323d; }
.conf { display: grid; grid-template-columns: 7.2rem 1fr 1fr; gap: 4px; font-size: 0.86rem; margin-top: 0.2rem; }
.conf .h { color: var(--muted); font-size: 0.72rem; letter-spacing: 0.05em; text-transform: uppercase; align-self: end; padding-bottom: 2px; }
.conf .lab { color: var(--muted); font-size: 0.78rem; align-self: center; }
.conf .cell { border-radius: 6px; padding: 0.5rem 0.2rem; text-align: center; font-weight: 620; font-variant-numeric: tabular-nums; }
.conf .ok { background: #e6f2ef; color: #0f6e63; }
.conf .bad { background: #fbeae6; color: #a8341f; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def examples() -> pd.DataFrame:
    return pd.DataFrame(json.loads((ART / "examples.json").read_text()))


@st.cache_resource(show_spinner=False)
def predictor(variant: str) -> core.Predictor:
    return core.Predictor(variant)


@st.cache_data(show_spinner="Scoring all 57,507 held-out traces...")
def live_evaluation(variant: str) -> dict:
    p = core.Predictor(variant)
    X, y = core.load_test_matrix(variant)
    score = p.score(X)
    out = core.metrics_at(y, score, p.threshold)
    out["threshold"] = p.threshold
    out["model"] = p.kind
    return out


def fmt_pct(x: float, digits: int = 1) -> str:
    return f"{100 * x:.{digits}f}%"


# ---------------------------------------------------------------- header
st.markdown(
    """
<div class="hero">
  <div class="kicker">Independent 2026 rebuild &middot; public HDFS_v1 data (Loghub) &middot; no company data</div>
  <h1>Predicting a failed Hadoop block write from the first 20 log lines</h1>
  <p class="sub">Hadoop logs a line every time it touches a file block: receiving it, copying it to
  another machine, finishing it, or hitting an error. Some block writes end in failure. This page asks
  whether the log alone can tell you, before the write finishes, that this one is going to fail.</p>
</div>
""",
    unsafe_allow_html=True,
)

st.markdown(
    """
<div class="note">
<b>What this is.</b> A 2026 rebuild of a data-science internship project at Shiash Info Solutions,
&ldquo;Predicting System Downtime using Machine Learning and Log Analysis&rdquo; (May&ndash;Jul 2023).
This page is new work on the public HDFS_v1 benchmark from Loghub. It uses no data and no results
from that internship, and it is not that internship's deliverable. The internship itself is evidenced
by the company's completion certificates, not by this app.
</div>
""",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------- 1. try a trace
st.markdown('<div class="section"><div class="num">01</div><h2>Put a block trace in</h2></div>', unsafe_allow_html=True)
st.markdown(
    '<p class="small">Real traces from the held-out test set, or paste your own log lines. '
    "The parser strips block ids, IP addresses, paths and numbers, counts how often each message "
    "template appears, and the model scores that row of counts.</p>",
    unsafe_allow_html=True,
)

with st.expander("How a log line becomes a number"):
    sample_line = "081110 215858 15494 INFO dfs.FSDataset: Unexpected error trying to delete block blk_-1234567890123456789. BlockInfo not found in volumeMap."
    st.markdown(
        "Every line loses the parts that change each time: block ids, IP addresses, file paths and "
        "numbers. What is left is the message template. Each trace then becomes a row of counts, "
        "31 numbers wide, which is what the model sees."
    )
    st.code(sample_line, language="text")
    st.markdown('<p class="small">becomes</p>', unsafe_allow_html=True)
    st.code(core.template_of(sample_line), language="text")

ex = examples()
controls = st.columns([1.1, 1.1, 1.4])
with controls[0]:
    variant = st.radio(
        "Model",
        options=["early", "full"],
        format_func=lambda v: "First 20 log lines (early warning)" if v == "early" else "Whole trace (detection)",
        index=0,
    )
with controls[1]:
    kind = st.selectbox("Trace", options=["A trace that failed", "A trace that completed normally", "Paste my own"])
with controls[2]:
    if kind != "Paste my own":
        pool = ex[ex.label == (1 if kind.startswith("A trace that failed") else 0)].reset_index(drop=True)
        options = list(range(min(40, len(pool))))
        pick = st.selectbox(
            "Which one",
            options=options,
            format_func=lambda i: f"trace {i + 1} · {int(pool.iloc[i].n_lines)} log lines",
            help=f"{len(pool)} examples of this kind; the first 40 are listed",
        )
        chosen = pool.iloc[pick]
        text = chosen.text
        truth = "failed" if int(chosen.label) == 1 else "completed normally"
    else:
        st.write("")
        st.caption("Edit the lines below, or clear them and paste a trace.")
        text = st.session_state.get("paste", "")
        truth = None

if kind == "Paste my own":
    text = st.text_area("Log lines", value=text, height=210, key="paste",
                        placeholder="081110 215858 15494 INFO dfs.DataNode$DataXceiver: Receiving block blk_-1234 src: /10.0.0.1:50010 dest: /10.0.0.1:50010")

p = predictor(variant)
raw_lines = core.lines_of(text)
used_lines = raw_lines[: core.EARLY] if variant == "early" else raw_lines
vec, seen, unknown = core.featurise(used_lines, p.template_list)
prob = float(p.score(vec)[0])
is_alert = p.alert(prob)

left, right = st.columns([1.35, 1.0])
with left:
    st.markdown(f'<p class="small">The trace going in ({len(raw_lines)} lines'
                + (f", first {len(used_lines)} used by this model" if variant == "early" else "")
                + (f"; actually {truth}" if truth else "") + ")</p>", unsafe_allow_html=True)
    st.markdown(
        f'<div class="logbox"><pre>{html.escape(text) if text.strip() else "(no lines yet)"}</pre></div>',
        unsafe_allow_html=True,
    )

with right:
    cls = "alert" if is_alert else "clear"
    label = "Alert: likely to fail" if is_alert else "No alert: looks normal"
    note = ("The model would flag this block while the write is still in progress."
            if is_alert else "The model would let this write finish without a warning.")
    if not text.strip():
        cls, label, note = "clear", "Waiting for log lines", "Paste or pick a trace to score it."
    st.markdown(
        f"""
<div class="verdict {cls}">
  <div class="vlabel">{label}</div>
  <div class="vprob">{fmt_pct(prob, 2) if text.strip() else "--"}</div>
  <div class="vsub">failure probability &middot; decision threshold {fmt_pct(p.threshold, 1)} &middot; {p.kind}</div>
  <div class="vnote">{note}</div>
</div>
""",
        unsafe_allow_html=True,
    )
    if unknown:
        st.caption(f"{unknown} line(s) matched no known template and were ignored.")

st.markdown("#### What the model saw")
if seen:
    tinfo = p.templates.set_index("template")
    suspicious = set(p.eval.get("suspicious_templates", []))
    rows = []
    for t, c in sorted(seen.items(), key=lambda kv: -kv[1]):
        info = tinfo.loc[t]
        rows.append({
            "template": t,
            "lines": int(c),
            "blocks in data with this template": int(info.blocks),
            "failure rate when it appears": round(100 * float(info.anomaly_rate_when_present), 1),
            "rare-and-suspicious": "yes" if t in suspicious else "",
        })
    tbl = pd.DataFrame(rows)
    st.dataframe(
        tbl,
        hide_index=True,
        width="stretch",
        column_config={
            "template": st.column_config.TextColumn("message template", width="large"),
            "lines": st.column_config.NumberColumn("count in this trace", width="small"),
            "blocks in data with this template": st.column_config.NumberColumn(format="%d"),
            "failure rate when it appears": st.column_config.NumberColumn(format="%.1f%%"),
        },
    )
    top = tbl.sort_values("failure rate when it appears", ascending=False).head(3)
    st.markdown(
        "The strongest signal in this trace: "
        + "; ".join(
            f"`{r.template[:70]}{'...' if len(r.template) > 70 else ''}` ({r['failure rate when it appears']:.1f}% of the "
            f"{r['blocks in data with this template']:,} blocks carrying it failed)"
            for _, r in top.iterrows()
        )
        + ". Those rates come from the training data; they explain the signal, they are not model "
          "attributions for this particular score."
    )
else:
    st.caption("No template matched, so the model has nothing to score yet.")

curve = p.arrival_curve(raw_lines) if raw_lines else pd.DataFrame()
if len(curve) > 1:
    st.markdown("#### As the trace arrives")
    early_threshold = predictor("early").threshold
    line = (
        alt.Chart(curve)
        .mark_line(point=alt.OverlayMarkDef(size=45), strokeWidth=2.2, color="#0f6e63")
        .encode(
            x=alt.X("lines seen:Q", title="log lines read so far", axis=alt.Axis(tickMinStep=1)),
            y=alt.Y("failure probability:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
            tooltip=[alt.Tooltip("lines seen:Q"), alt.Tooltip("failure probability:Q", format=".3f")],
        )
    )
    rule = (
        alt.Chart(pd.DataFrame({"y": [early_threshold]}))
        .mark_rule(strokeDash=[5, 4], color="#a8341f")
        .encode(y="y:Q")
    )
    st.altair_chart((line + rule).properties(height=230), width="stretch")
    st.caption(
        f"Dashed line: the alert threshold ({fmt_pct(early_threshold, 1)}). "
        "Each point is the first-20-lines model's verdict after reading that many lines, so you can see "
        "how early the warning would have fired."
    )

# ---------------------------------------------------------------- 2. live evaluation
st.markdown('<div class="section"><div class="num">02</div><h2>The held-out test set, scored in front of you</h2></div>', unsafe_allow_html=True)
st.markdown(
    '<p class="small">57,507 block traces the model never saw during training or threshold tuning. '
    "They are scored live when this page loads: the numbers below are computed from the shipped model, "
    "not copied from a results file.</p>",
    unsafe_allow_html=True,
)

eval_cols = st.columns(2)
for col, v in zip(eval_cols, ("early", "full")):
    m = live_evaluation(v)
    with col:
        title = "First 20 log lines" if v == "early" else "Whole trace"
        st.markdown(f"**{title}**")
        k = st.columns(3)
        k[0].metric("Precision", fmt_pct(m["precision"]))
        k[1].metric("Recall", fmt_pct(m["recall"]))
        k[2].metric("F1", f"{m['f1']:.3f}")
        st.caption(
            f"{m['tp']:,} of {m['failures']:,} failing blocks caught &middot; {m['fp']:,} false alarms "
            f"&middot; {m['alerts_per_1000_blocks']:.1f} alerts per 1,000 blocks"
        )
        st.markdown(
            f"""
<div class="conf">
  <div></div><div class="h">predicted normal</div><div class="h">predicted failure</div>
  <div class="lab">actually normal</div><div class="cell ok">{m['tn']:,}</div><div class="cell bad">{m['fp']:,}</div>
  <div class="lab">actually failing</div><div class="cell bad">{m['fn']:,}</div><div class="cell ok">{m['tp']:,}</div>
</div>
""",
            unsafe_allow_html=True,
        )

st.markdown("##### Does that match what the project published?")
cmp_rows = []
for v in ("early", "full"):
    live = live_evaluation(v)
    pub = core.load_published(v)["models"]["gradient_boosting"]["at_dev_best_f1"]
    cmp_rows.append({
        "model": "first 20 lines" if v == "early" else "whole trace",
        "threshold": f"{live['threshold']:.4f}",
        "precision (live)": f"{live['precision']:.4f}",
        "precision (published)": f"{pub['precision']:.4f}",
        "recall (live)": f"{live['recall']:.4f}",
        "recall (published)": f"{pub['recall']:.4f}",
        "F1 (live)": f"{live['f1']:.4f}",
        "F1 (published)": f"{pub['f1']:.4f}",
    })
st.dataframe(pd.DataFrame(cmp_rows), hide_index=True, width="stretch")
st.caption(
    "Identical, as they should be: the shipped model is the one the repo trained, re-run here on the same "
    "test rows. The thresholds were chosen on the dev split, then applied unchanged to the test split."
)

# ---------------------------------------------------------------- 3. numbers and caveats
st.markdown('<div class="section"><div class="num">03</div><h2>Every model, and what the numbers do not mean</h2></div>', unsafe_allow_html=True)

for v in ("early", "full"):
    pub = core.load_published(v)
    rows = []
    for name, mm in pub["models"].items():
        if name == "always_normal":
            rows.append({"model": "always normal (baseline)", "precision": 0.0, "recall": 0.0, "f1": 0.0,
                         "false alarms": 0, "PR-AUC": mm.get("pr_auc", 0.0)})
            continue
        at = mm.get("at_dev_best_f1") or mm
        rows.append({
            "model": name.replace("_", " "),
            "precision": at["precision"], "recall": at["recall"], "f1": at["f1"],
            "false alarms": at["fp"], "PR-AUC": mm.get("pr_auc", 0.0),
        })
    tbl = pd.DataFrame(rows).sort_values("PR-AUC", ascending=False)
    st.markdown(f"**{'First 20 log lines (early warning)' if v == 'early' else 'Whole trace (detection)'}**")
    st.dataframe(
        tbl, hide_index=True, width="stretch",
        column_config={
            "precision": st.column_config.NumberColumn(format="%.3f"),
            "recall": st.column_config.NumberColumn(format="%.3f"),
            "f1": st.column_config.NumberColumn(format="%.3f"),
            "false alarms": st.column_config.NumberColumn(format="%d"),
            "PR-AUC": st.column_config.NumberColumn(format="%.4f"),
        },
    )
st.caption("Accuracy is left out on purpose: only 2.9% of blocks fail, so a model that never raises an "
           "alarm scores 97.1% accuracy and catches nothing.")

fig_a, fig_b = st.columns(2)
with fig_a:
    st.image(str(ART / "figures" / "pr_curve_early.png"), caption="Precision vs recall, first-20-lines variant")
with fig_b:
    st.image(str(ART / "figures" / "template_signal.png"), caption="Which log events come with failure")

st.markdown(
    """
- **The whole-trace number is detection, not prediction.** The failure evidence is usually already in
  the trace. The first-20-lines model is the honest early-warning number, and it is the one to quote.
- **The published split is random over traces**, so traces from the same job or time window can sit in
  both train and test. That flatters every model here, including the baselines.
- **Labels are per block trace**, assigned by the benchmark's own hand-written rules: they mark "this
  trace contains an anomaly", not "this block failed at 14:32".
- **One system, one workload.** Nothing here transfers to another system without retraining on that
  system's logs. On new logs, expect well below 0.99.
- **The parser is a small hand-written normaliser**, not a learned one. A different normaliser would
  produce a different, probably similar, feature set.
"""
)

# ---------------------------------------------------------------- 4. what this is
st.markdown('<div class="section"><div class="num">04</div><h2>What this is, and what it is not</h2></div>', unsafe_allow_html=True)
c1, c2 = st.columns(2)
with c1:
    st.markdown(
        """
**This page**

- A working failure-warning model over Hadoop (HDFS) block logs, trained on the public HDFS_v1
  benchmark from Loghub: 575,061 block traces, 11.2M log lines, 16,838 of them anomalous.
- A rebuild of a 2023 internship project, redone in 2026 with the numbers recorded and the code
  published, so every claim here can be checked.
- The same stack as the rest of the portfolio: Python, pandas, scikit-learn, and Streamlit for the
  live page.
"""
    )
with c2:
    st.markdown(
        """
**Not this page**

- Not the internship deliverable, and not the company's data or results. No Shiash data was used at
  any point, and no Shiash result is reproduced here.
- Not a production monitoring system. It scores one block trace at a time from log text; a real
  deployment would need that system's own logs to retrain on.
- Not a claim of 99% accuracy on new systems. See the caveats above.
"""
    )

st.markdown(
    """
<p class="small">
<span class="tag">Dataset</span> HDFS_v1, <a href="https://github.com/logpai/loghub">Loghub</a> (LogPAI),
block-level mirror <code>shawhin/HDFS_v1_blocks</code>. Free for research or academic use with attribution
to Loghub (Zhu et al., ISSRE 2023); the data derives from Xu et al., SOSP 2009.
<span class="tag">Code</span> <a href="https://github.com/Bharathpurvath/hdfs-downtime-prediction">hdfs-downtime-prediction</a>
holds the full pipeline (download, parse, merge, train, evaluate, figures). This page adds the trained
models and a sample of held-out traces so the model can be tried without the 211 MB dataset.
</p>
""",
    unsafe_allow_html=True,
)
