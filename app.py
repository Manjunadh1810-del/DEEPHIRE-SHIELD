"""DeepHire Shield - premium demo UI.

Paste a job posting, get "Genuine" or "Fraudulent" with a fraud score.
Flow: job text -> BERT features -> trained classifier -> verdict.
(SMOBD-SMOTE is used only while training, so it is not part of this app.)

Run:  streamlit run app.py        (needs the model_export folder next to this file)
"""
import html as _html
import re
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import streamlit as st

MODEL_DIR = Path(__file__).parent / "model_export"
THRESHOLD = 0.5
GAUGE_LEN = 282.74  # length of the semicircle path used by the gauge


# ----------------------------------------------------------------------------
# Model code (heavy imports are loaded lazily so the page paints instantly)
# ----------------------------------------------------------------------------
def clean(text: str) -> str:
    """Same cleaning as step1_prepare_data.py."""
    text = re.sub(r"<[^>]+>", " ", str(text))
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"\S+@\S+\.\S+", " ", text)
    text = re.sub(r"&[a-z]+;|&#\d+;", " ", text)
    text = re.sub(r"[^\w\s.,;:!?$%&()'/+-]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


@st.cache_resource(show_spinner="Loading BERT and the classifier (first time only)...")
def load_resources():
    import torch
    import torch.nn as nn
    from transformers import AutoModel, AutoTokenizer

    class DenseNet(nn.Module):
        """Same layers as in step4_tune_and_evaluate.py (the baseline classifier)."""
        def __init__(self, dropout=0.5):
            super().__init__()
            self.net = nn.Sequential(nn.Dropout(dropout), nn.Linear(768, 128), nn.ReLU(),
                                     nn.Linear(128, 32), nn.ReLU(), nn.Linear(32, 1))

        def forward(self, x):
            return self.net(x).squeeze(1)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained("bert-base-uncased")
    bert = AutoModel.from_pretrained("bert-base-uncased").to(device).eval()
    clf = DenseNet()
    clf.load_state_dict(torch.load(MODEL_DIR / "baseline.pt", map_location="cpu"))
    clf = clf.to(device).eval()
    sc = np.load(MODEL_DIR / "scaler.npz")
    return device, tok, bert, clf, sc["mu"], sc["sd"]


def fraud_probability(text: str) -> float:
    import torch
    device, tok, bert, clf, mu, sd = load_resources()
    with torch.inference_mode():
        enc = tok([text], padding=True, truncation=True, max_length=512, return_tensors="pt").to(device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            hidden = bert(**enc).last_hidden_state
        mask = enc["attention_mask"].unsqueeze(-1).to(hidden.dtype)
        vec = ((hidden * mask).sum(1) / mask.sum(1).clamp(min=1)).float().cpu().numpy()
        x = torch.tensor((vec - mu) / sd, dtype=torch.float32).to(device)
        return float(torch.sigmoid(clf(x)).item())


# ----------------------------------------------------------------------------
# Look and feel
# ----------------------------------------------------------------------------
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@500;600;700;800&family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@500&display=swap');
:root{--bg:#070b14;--card:rgba(255,255,255,.045);--line:rgba(255,255,255,.09);--txt:#e8eefc;--mut:#8fa1bd;--c1:#22d3ee;--c2:#8b5cf6;--ok:#34d399;--warn:#fbbf24;--bad:#fb7185}
html,body,.stApp{font-family:'Inter',system-ui,-apple-system,'Segoe UI',sans-serif;color:var(--txt)}
.stApp{background:radial-gradient(1100px 560px at 8% -8%,rgba(139,92,246,.26),transparent 60%),radial-gradient(900px 520px at 100% 0%,rgba(34,211,238,.17),transparent 55%),#070b14}
.stApp::before{content:"";position:fixed;top:0;right:0;bottom:0;left:0;pointer-events:none;z-index:0;background-image:linear-gradient(rgba(255,255,255,.035) 1px,transparent 1px),linear-gradient(90deg,rgba(255,255,255,.035) 1px,transparent 1px);background-size:44px 44px;-webkit-mask-image:radial-gradient(ellipse at 50% 0%,#000 20%,transparent 75%);mask-image:radial-gradient(ellipse at 50% 0%,#000 20%,transparent 75%)}
#MainMenu,footer,header[data-testid="stHeader"],[data-testid="stToolbar"],[data-testid="stDecoration"],[data-testid="stSidebar"],[data-testid="collapsedControl"],[data-testid="stSidebarCollapsedControl"],[data-testid="stStatusWidget"]{display:none !important}
.block-container{max-width:1180px;padding-top:2.2rem;padding-bottom:3rem;position:relative;z-index:1}
@keyframes up{from{opacity:0;transform:translateY(12px)}to{opacity:1;transform:none}}
@keyframes draw{from{stroke-dashoffset:282.74}}
@keyframes pulse{0%,100%{opacity:.55}50%{opacity:1}}

.hero{display:flex;align-items:center;gap:22px;margin-bottom:22px;animation:up .6s ease both}
.logo{width:78px;height:78px;flex:none;filter:drop-shadow(0 0 22px rgba(34,211,238,.45))}
.eyebrow{font:500 .72rem 'JetBrains Mono',monospace;letter-spacing:.22em;color:var(--c1)}
.title{font:800 3rem/1.05 'Sora',sans-serif;margin:.3rem 0 .45rem;letter-spacing:-.02em}
.title span{background:linear-gradient(90deg,var(--c1),var(--c2));-webkit-background-clip:text;background-clip:text;color:var(--c1)}
.lead{margin:0;color:var(--mut);max-width:660px;font-size:1.02rem;line-height:1.6}
.chips{display:flex;flex-wrap:wrap;gap:8px;margin-top:14px}
.chips span{font:500 .72rem 'JetBrains Mono',monospace;padding:5px 11px;border:1px solid var(--line);border-radius:999px;background:var(--card);color:#c7d4ea}

.stats{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin:6px 0 26px;animation:up .7s ease both}
.stat{padding:16px 18px;border:1px solid var(--line);border-radius:16px;background:linear-gradient(180deg,rgba(255,255,255,.06),rgba(255,255,255,.02));-webkit-backdrop-filter:blur(8px);backdrop-filter:blur(8px)}
.stat b{display:block;font:700 1.75rem 'Sora',sans-serif;background:linear-gradient(90deg,#fff,#a5f3fc);-webkit-background-clip:text;background-clip:text;color:#fff}
.stat span{font-size:.8rem;color:var(--mut)}

.st-key-input_card,.st-key-result_card,.st-key-history_card,.st-key-tips_card{border:1px solid var(--line);border-radius:22px;background:linear-gradient(180deg,rgba(255,255,255,.065),rgba(255,255,255,.025));-webkit-backdrop-filter:blur(14px);backdrop-filter:blur(14px);padding:1.25rem 1.35rem 1.35rem;box-shadow:0 22px 60px rgba(0,0,0,.38),inset 0 1px 0 rgba(255,255,255,.07)}
.card-h{display:flex;align-items:center;gap:10px;font:600 1.05rem 'Sora',sans-serif;margin:0 0 .35rem}
.card-h i{font:500 .68rem 'JetBrains Mono',monospace;font-style:normal;color:#04101c;background:linear-gradient(135deg,var(--c1),var(--c2));padding:3px 8px;border-radius:7px}
.card-sub{color:var(--mut);font-size:.86rem;margin:0 0 .5rem}

.stTextInput label p,.stTextArea label p{color:#9fb0c8 !important;font-size:.72rem !important;text-transform:uppercase;letter-spacing:.09em;font-weight:600}
div[data-baseweb="input"],div[data-baseweb="textarea"],div[data-baseweb="base-input"]{background:rgba(5,9,18,.55) !important;border:1px solid rgba(255,255,255,.1) !important;border-radius:13px !important}
div[data-baseweb="input"] input,div[data-baseweb="textarea"] textarea{background:transparent !important;color:var(--txt) !important;font-size:.95rem !important}
div[data-baseweb="input"]:focus-within,div[data-baseweb="textarea"]:focus-within{border-color:var(--c1) !important;box-shadow:0 0 0 3px rgba(34,211,238,.16) !important}
.stTextInput input::placeholder,.stTextArea textarea::placeholder{color:#5d6f8c !important}

.stButton>button{border-radius:13px;font:600 .9rem 'Inter',sans-serif;padding:.65rem 1rem;border:1px solid var(--line);background:rgba(255,255,255,.04);color:var(--txt);transition:all .18s ease}
.stButton>button p{color:inherit;font-weight:inherit}
.stButton>button:hover{border-color:rgba(34,211,238,.65);transform:translateY(-1px);color:#fff;background:rgba(34,211,238,.08)}
.stButton>button[kind="primary"],.stButton>button[data-testid="stBaseButton-primary"]{border:0;background:linear-gradient(135deg,#22d3ee,#8b5cf6);color:#04101c;font-weight:700;letter-spacing:.01em;box-shadow:0 12px 32px rgba(99,102,241,.4)}
.stButton>button[kind="primary"]:hover,.stButton>button[data-testid="stBaseButton-primary"]:hover{filter:brightness(1.1);box-shadow:0 16px 40px rgba(99,102,241,.55);color:#04101c}

.res-top{display:flex;justify-content:space-between;align-items:center;margin:.2rem 0 .4rem}
.pill{display:inline-flex;align-items:center;gap:8px;padding:7px 15px;border-radius:999px;font:700 .86rem 'Sora',sans-serif;border:1px solid}
.pill i{width:8px;height:8px;border-radius:50%;background:currentColor;box-shadow:0 0 12px currentColor;animation:pulse 1.8s ease-in-out infinite}
.p-good{color:var(--ok);background:rgba(52,211,153,.1);border-color:rgba(52,211,153,.38)}
.p-warn{color:var(--warn);background:rgba(251,191,36,.1);border-color:rgba(251,191,36,.38)}
.p-bad{color:var(--bad);background:rgba(251,113,133,.1);border-color:rgba(251,113,133,.4)}
.p-idle{color:var(--mut);background:rgba(255,255,255,.04);border-color:var(--line)}
.mono{font:500 .72rem 'JetBrains Mono',monospace;color:var(--mut)}
.gauge-wrap{position:relative;width:300px;max-width:100%;margin:12px auto 6px}
.gauge{width:100%;display:block;overflow:visible}
.g-track{fill:none;stroke:rgba(255,255,255,.09);stroke-width:14;stroke-linecap:round}
.g-arc{fill:none;stroke:url(#gg);stroke-width:14;stroke-linecap:round;animation:draw 1.2s cubic-bezier(.2,.8,.2,1) both;filter:drop-shadow(0 0 8px rgba(139,92,246,.45))}
.g-val{position:absolute;left:0;right:0;bottom:0;text-align:center}
.g-val b{display:block;font:800 2.7rem/1 'Sora',sans-serif}
.g-val span{font:500 .64rem 'JetBrains Mono',monospace;letter-spacing:.22em;color:var(--mut)}
.risk{display:flex;justify-content:space-between;align-items:center;padding:12px 15px;border:1px solid var(--line);border-radius:14px;background:rgba(255,255,255,.03);margin:16px 0 12px;font-size:.88rem;color:var(--mut)}
.risk b{font:700 .92rem 'Sora',sans-serif}
.c-good{color:var(--ok)}.c-warn{color:var(--warn)}.c-bad{color:var(--bad)}.c-idle{color:var(--mut)}
.advice{margin:0;color:#c3d0e6;font-size:.92rem;line-height:1.65}
.note{padding:11px 14px;border-radius:12px;border:1px solid rgba(251,191,36,.38);background:rgba(251,191,36,.08);color:#fde68a;font-size:.86rem;margin:.3rem 0 .6rem}

.hist{display:flex;align-items:center;gap:10px;padding:9px 0;border-bottom:1px solid var(--line);font-size:.86rem}
.hist:last-child{border-bottom:0}
.hist .dot{width:9px;height:9px;border-radius:50%;flex:none}
.hist .t{flex:1;color:#cfd9ec;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.hist .s{font:500 .76rem 'JetBrains Mono',monospace;color:var(--mut)}
.tip{display:flex;gap:10px;align-items:flex-start;padding:7px 0;color:#c3d0e6;font-size:.88rem;line-height:1.5}
.tip i{flex:none;width:20px;height:20px;border-radius:7px;background:rgba(34,211,238,.12);color:var(--c1);font-style:normal;font-size:.72rem;display:flex;align-items:center;justify-content:center;margin-top:1px}

.sec-title{font:700 1.2rem 'Sora',sans-serif;margin:36px 0 14px}
.steps{display:grid;grid-template-columns:repeat(4,1fr);gap:14px}
.step{padding:18px;border:1px solid var(--line);border-radius:18px;background:var(--card)}
.step .n{font:500 .7rem 'JetBrains Mono',monospace;color:var(--c1);letter-spacing:.12em}
.step b{display:block;font:600 1rem 'Sora',sans-serif;margin:7px 0 5px}
.step p{margin:0;color:var(--mut);font-size:.84rem;line-height:1.55}
.foot{margin-top:38px;padding-top:18px;border-top:1px solid var(--line);color:var(--mut);font-size:.8rem;text-align:center;line-height:1.75}
@supports ((-webkit-background-clip:text) or (background-clip:text)){.title span,.stat b{color:transparent}}
@media (max-width:900px){.stats,.steps{grid-template-columns:repeat(2,1fr)}.hero{flex-direction:column;align-items:flex-start}.title{font-size:2.3rem}}
</style>
"""

LOGO = (
    '<svg class="logo" viewBox="0 0 64 64" fill="none" xmlns="http://www.w3.org/2000/svg">'
    '<defs><linearGradient id="lg" x1="8" y1="4" x2="56" y2="60" gradientUnits="userSpaceOnUse">'
    '<stop offset="0" stop-color="#22d3ee"/><stop offset="1" stop-color="#8b5cf6"/></linearGradient></defs>'
    '<path d="M32 4 56 13v19c0 14-10 24-24 28C18 56 8 46 8 32V13L32 4Z" fill="url(#lg)" fill-opacity=".18" stroke="url(#lg)" stroke-width="2.5" stroke-linejoin="round"/>'
    '<path d="M21 32.5 29 40.5 44 23.5" stroke="url(#lg)" stroke-width="4.5" stroke-linecap="round" stroke-linejoin="round"/></svg>'
)

SAMPLES = {
    "genuine": (
        "Software Engineer",
        "We are a product company building cloud software for retail businesses. Our team of 200 engineers works from our office in Hyderabad.",
        "We are looking for a Software Engineer to join our backend team. Responsibilities include designing REST APIs, writing unit tests, "
        "reviewing code and deploying services on AWS. Requirements: 3+ years of experience with Python or Java, good knowledge of SQL databases, "
        "and a Bachelor's degree in Computer Science or a related field. We offer health insurance, paid leave and a yearly learning budget.",
    ),
    "suspicious": (
        "Data Entry Work From Home",
        "",
        "URGENT HIRING!!! Work from home and earn $5000 per week. No experience needed, no interview. Just pay a small registration fee of $50 "
        "to receive your starter kit and start today. Limited seats, apply now and send your bank details and ID to confirm your position.",
    ),
}


def md(markup: str) -> None:
    """Render raw HTML. Newlines are collapsed so Markdown never treats indented lines as code."""
    st.markdown(re.sub(r"\s*\n\s*", " ", markup.strip()), unsafe_allow_html=True)


def esc(t: str) -> str:
    return _html.escape(str(t)).replace("$", "&#36;")


def card(key: str):
    try:
        return st.container(key=key)
    except TypeError:  # very old Streamlit without container keys
        return st.container(border=True)


def wide_button(label: str, **kw):
    try:
        return st.button(label, width="stretch", **kw)
    except TypeError:
        return st.button(label, use_container_width=True, **kw)


def gauge_svg(p: float) -> str:
    off = GAUGE_LEN * (1 - max(0.0, min(1.0, p)))
    arc = "M20 110 A90 90 0 0 1 200 110"
    return (
        '<svg class="gauge" viewBox="0 0 220 124" xmlns="http://www.w3.org/2000/svg">'
        '<defs><linearGradient id="gg" x1="20" y1="0" x2="200" y2="0" gradientUnits="userSpaceOnUse">'
        '<stop offset="0" stop-color="#34d399"/><stop offset=".55" stop-color="#fbbf24"/><stop offset="1" stop-color="#fb7185"/></linearGradient></defs>'
        f'<path d="{arc}" class="g-track" fill="none" stroke="rgba(255,255,255,0.09)" stroke-width="14" stroke-linecap="round"/>'
        f'<path d="{arc}" class="g-arc" fill="none" stroke="url(#gg)" stroke-width="14" stroke-linecap="round" style="stroke-dasharray:{GAUGE_LEN};stroke-dashoffset:{off:.2f}"/></svg>'
    )


def verdict_of(p: float):
    """Return (label, pill class, text class, risk text, advice)."""
    if p >= THRESHOLD:
        risk = "Very high" if p >= 0.8 else "High"
        return ("Fraudulent", "p-bad", "c-bad", risk,
                "Do not pay any fee or share bank, ID or OTP details. Verify the employer on its official website "
                "and contact them directly before replying.")
    if p >= 0.30:
        return ("Genuine (borderline)", "p-warn", "c-warn", "Caution",
                "The model leans genuine but sees some warning signs. Check the company independently before "
                "sharing personal details.")
    return ("Genuine", "p-good", "c-good", "Low",
            "The model found no strong fraud signals, but scams can look professional. Always verify the company "
            "before sharing personal details.")


def result_html(r) -> str:
    if r is None:
        return (
            '<div class="res-top"><span class="pill p-idle"><i></i>Awaiting posting</span><span class="mono">ready</span></div>'
            f'<div class="gauge-wrap">{gauge_svg(0)}<div class="g-val"><b>--</b><span>FRAUD SCORE</span></div></div>'
            '<div class="risk"><span>Risk level</span><b class="c-idle">Not analysed yet</b></div>'
            '<p class="advice">Paste a job posting on the left and press <b>Analyse posting</b>. '
            'The score runs from 0% (looks genuine) to 100% (looks like a scam).</p>'
        )
    label, pill, tcls, risk, advice = verdict_of(r["p"])
    return (
        f'<div class="res-top"><span class="pill {pill}"><i></i>{label}</span><span class="mono">analysed in {r["secs"]:.1f}s</span></div>'
        f'<div class="gauge-wrap">{gauge_svg(r["p"])}<div class="g-val"><b>{r["p"] * 100:.0f}%</b><span>FRAUD SCORE</span></div></div>'
        f'<div class="risk"><span>Risk level</span><b class="{tcls}">{risk}</b></div>'
        f'<p class="advice">{advice}</p>'
    )


def history_html(items) -> str:
    rows = ""
    for h in items:
        _, _, tcls, _, _ = verdict_of(h["p"])
        color = {"c-good": "#34d399", "c-warn": "#fbbf24", "c-bad": "#fb7185"}[tcls]
        rows += (f'<div class="hist"><span class="dot" style="background:{color};box-shadow:0 0 10px {color}"></span>'
                 f'<span class="t">{esc(h["title"])}</span><span class="s">{h["p"] * 100:.0f}% &middot; {h["when"]}</span></div>')
    return '<div class="card-h"><i>03</i>Recent checks</div>' + rows


TIPS = [
    "Real employers never ask you to pay money to get a job.",
    "Check the company's official website and contact details yourself.",
    "Be careful with high pay for very little work.",
    "Never share bank, ID or OTP details before a verified offer.",
]


# ----------------------------------------------------------------------------
# State and callbacks
# ----------------------------------------------------------------------------
st.set_page_config(page_title="DeepHire Shield", page_icon="🛡️", layout="wide", initial_sidebar_state="collapsed")
for _k, _v in {"in_title": "", "in_company": "", "in_desc": "", "result": None, "history": [], "notice": None}.items():
    st.session_state.setdefault(_k, _v)


def load_sample(kind: str) -> None:
    t, c, d = SAMPLES[kind]
    st.session_state.in_title, st.session_state.in_company, st.session_state.in_desc = t, c, d
    st.session_state.result, st.session_state.notice = None, None


def clear_all() -> None:
    st.session_state.in_title = st.session_state.in_company = st.session_state.in_desc = ""
    st.session_state.result, st.session_state.notice = None, None


# ===== PAGE =====
st.markdown(re.sub(r"\s*\n\s*", " ", CSS.strip()), unsafe_allow_html=True)

md(f"""
<div class="hero">{LOGO}
<div><div class="eyebrow">AI-POWERED JOB SCAM DETECTION</div>
<div class="title">DeepHire <span>Shield</span></div>
<p class="lead">Paste any job posting and get an instant fraud score. A BERT language model reads the text and a trained neural network decides whether it looks genuine or like a scam.</p>
<div class="chips"><span>BERT</span><span>SMOBD-SMOTE</span><span>Neural Network</span><span>Final-year project</span></div></div></div>
""")
md("""
<div class="stats">
<div class="stat"><b>46,521</b><span>Job postings used</span></div>
<div class="stat"><b>704</b><span>Fraudulent examples</span></div>
<div class="stat"><b>82.3%</b><span>Fraud recall (test set)</span></div>
<div class="stat"><b>90.6%</b><span>Balanced accuracy (test set)</span></div>
</div>
""")

if not (MODEL_DIR / "baseline.pt").exists():
    st.error("The model_export folder (baseline.pt and scaler.npz) was not found next to app.py. "
             "Create it by running step5_export_model.py, then copy the folder here.")
    st.stop()

left, right = st.columns([1.08, 0.92], gap="large")

with left:
    with card("input_card"):
        md('<div class="card-h"><i>01</i>Job posting</div>'
           '<p class="card-sub">Paste the advertisement text exactly as you received it.</p>')
        st.text_input("Job title (optional)", key="in_title", placeholder="e.g. Data Entry Executive")
        st.text_area("Company description (optional)", key="in_company", height=88, placeholder="About the company...")
        st.text_area("Job description", key="in_desc", height=200, placeholder="Paste the job posting text here...")
        analyse = wide_button("Analyse posting  \u2192", type="primary", key="btn_go")
        c1, c2, c3 = st.columns(3)
        with c1:
            wide_button("Genuine sample", key="btn_s1", on_click=load_sample, args=("genuine",))
        with c2:
            wide_button("Scam sample", key="btn_s2", on_click=load_sample, args=("suspicious",))
        with c3:
            wide_button("Clear", key="btn_clear", on_click=clear_all)

        if analyse:
            title, company, desc = st.session_state.in_title, st.session_state.in_company, st.session_state.in_desc
            if len(desc.split()) < 10:
                st.session_state.notice = "Please paste a longer job description (at least 10 words). The model was trained on full postings."
            else:
                st.session_state.notice = None
                parts = []
                if clean(title):
                    parts.append(f"Title: {clean(title)}")
                if clean(company):
                    parts.append(f"Company Profile: {clean(company)}")
                parts.append(f"Description: {clean(desc)}")
                with st.spinner("Reading the posting with BERT..."):
                    load_resources()
                    t0 = time.perf_counter()
                    p = fraud_probability(" ".join(parts))
                    secs = time.perf_counter() - t0
                st.session_state.result = {"p": p, "secs": secs}
                st.session_state.history = ([{"title": title.strip() or desc.strip()[:48] + "...", "p": p,
                                              "when": datetime.now().strftime("%H:%M")}] + st.session_state.history)[:5]

with right:
    with card("result_card"):
        md('<div class="card-h"><i>02</i>Analysis</div>')
        if st.session_state.notice:
            md(f'<div class="note">{esc(st.session_state.notice)}</div>')
        md(result_html(st.session_state.result))
    if st.session_state.history:
        with card("history_card"):
            md(history_html(st.session_state.history))
    with card("tips_card"):
        md('<div class="card-h"><i>!</i>Stay safe checklist</div>'
           + "".join(f'<div class="tip"><i>&#10003;</i><span>{esc(t)}</span></div>' for t in TIPS))

md("""
<div class="sec-title">How it works</div>
<div class="steps">
<div class="step"><div class="n">STEP 01</div><b>Clean</b><p>HTML, links and emails are removed so only the real posting text is left.</p></div>
<div class="step"><div class="n">STEP 02</div><b>Understand</b><p>BERT reads the text and turns it into a 768-number fingerprint of its meaning.</p></div>
<div class="step"><div class="n">STEP 03</div><b>Score</b><p>A neural network trained on thousands of postings gives a fraud score from 0 to 1.</p></div>
<div class="step"><div class="n">STEP 04</div><b>Verdict</b><p>A score of 50% or more is shown as Fraudulent, anything lower as Genuine.</p></div>
</div>
<div class="foot">DeepHire Shield &middot; Final-year project, Godavari Global University<br>
Research prototype. The fraud score is a model estimate, not proof, and the risk bands are for display only.</div>
""")

# Warm the model up after the page has been drawn, so the first analysis is fast.
load_resources()
