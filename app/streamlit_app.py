"""The public demo: ask a question about the FY2025 annual reports of KLK, IOI and SD Guthrie.

  streamlit run app/streamlit_app.py

It uses the evaluated pipeline unchanged (plantrag.answer.answer_question with the hybrid retriever, top 10, no
decomposition). Everything specific to the website is in this folder.
"""
import html
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from app import content, guard  # noqa: E402
from app.engine import Engine  # noqa: E402
from plantrag.answer import REFUSAL, TOP_K, answer_question, marked_text, pages_label  # noqa: E402

st.set_page_config(page_title="Plantation Annual Report Q&A", page_icon="🌴", layout="wide")

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stMarkdown, button, input {font-family: 'Inter', system-ui, sans-serif;}
.block-container {max-width: 1100px; padding-top: 1.6rem; padding-bottom: 3rem;}
header[data-testid="stHeader"] {background: transparent;}
[data-testid="stToolbar"] {display: none;}

/* hero */
.hero {position: relative; overflow: hidden; color: #eef3ec; padding: 2.6rem 2.6rem 2.2rem; border-radius: 22px;
       background: radial-gradient(circle at 88% 15%, rgba(255,214,120,.22) 0, transparent 38%),
                   radial-gradient(circle at 8% 110%, rgba(140,200,150,.25) 0, transparent 45%),
                   linear-gradient(135deg, #0f3324 0%, #17553a 55%, #2a7a50 100%);
       box-shadow: 0 10px 30px rgba(15,51,36,.18); margin-bottom: 1.1rem;}
.eyebrow {font-size: .74rem; letter-spacing: .14em; text-transform: uppercase; color: #ffd98a; font-weight: 700;}
.hero h1 {color: #fff; font-size: 2.55rem; font-weight: 800; letter-spacing: -.02em; margin: .35rem 0 .55rem; line-height: 1.1;}
.hero p {font-size: 1.08rem; line-height: 1.6; margin: 0 0 1.2rem; color: #dfe9dc; max-width: 720px;}
.hero .links a {display: inline-block; text-decoration: none; font-weight: 600; font-size: .92rem; border-radius: 10px;
                padding: .5rem 1rem; margin: .2rem .5rem 0 0;}
.hero .links a.primary {background: #ffd98a; color: #0f3324;}
.hero .links a.ghost {border: 1px solid rgba(255,255,255,.35); color: #fff;}
.chip {display: inline-block; background: rgba(255,255,255,.10); border: 1px solid rgba(255,255,255,.22);
       border-radius: 999px; padding: .22rem .75rem; margin: 0 .35rem .4rem 0; font-size: .8rem; color: #f2f6f0;}

/* KPI strip */
.kpis {display: grid; grid-template-columns: repeat(4, 1fr); gap: .8rem; margin: 0 0 1.4rem;}
.kpi {background: #fff; border: 1px solid #e3e8e0; border-radius: 16px; padding: 1rem 1.1rem;}
.kpi .v {font-size: 1.55rem; font-weight: 800; color: #0f3324; letter-spacing: -.01em;}
.kpi .l {font-size: .8rem; color: #5d6d64; line-height: 1.35; margin-top: .15rem;}
@media (max-width: 760px) {.kpis {grid-template-columns: repeat(2, 1fr);} .hero h1 {font-size: 1.9rem;}}

/* section titles */
.section {font-size: .78rem; letter-spacing: .12em; text-transform: uppercase; font-weight: 700; color: #2a7a50;
          margin: 1.1rem 0 .5rem;}

/* example buttons as cards */
div[data-testid="stButton"] > button {background: #fff; color: #1d2a22; border: 1px solid #e3e8e0; border-radius: 14px;
       padding: .85rem 1rem; min-height: 3.4rem; font-weight: 600; text-align: left; justify-content: flex-start;
       box-shadow: 0 1px 2px rgba(15,51,36,.04); transition: all .15s ease;}
div[data-testid="stButton"] > button:hover {border-color: #2a7a50; color: #17553a; transform: translateY(-1px);
       box-shadow: 0 6px 16px rgba(15,51,36,.10);}
div[data-testid="stForm"] {background: #fff; border: 1px solid #e3e8e0; border-radius: 16px; padding: 1rem 1.1rem .4rem;}

/* answer card */
.card {background: #fff; border: 1px solid #e3e8e0; border-left: 6px solid #2a7a50; border-radius: 16px;
       padding: 1.4rem 1.6rem; margin: 1rem 0 1.2rem; box-shadow: 0 4px 18px rgba(15,51,36,.07); color: #1d2a22;}
.card.no {border-left-color: #c9922e;} .card.bad {border-left-color: #b42318;}
.question {color: #5d6d64; font-size: .95rem; margin: .7rem 0 .2rem;}
.answer {font-size: 1.45rem; font-weight: 700; color: #0f3324; line-height: 1.4; margin: .2rem 0 .9rem; letter-spacing: -.01em;}
.answer.soft {font-size: 1.05rem; font-weight: 500; color: #3b4a41;}
.status {display: inline-block; border-radius: 999px; padding: .18rem .7rem; font-size: .72rem; font-weight: 700;
         letter-spacing: .06em; text-transform: uppercase;}
.status.ok {background: #e2f3e7; color: #17553a;} .status.no {background: #fbefd9; color: #7a5208;}
.status.bad {background: #fde4e2; color: #8f1b13;}
.cite {display: inline-flex; align-items: center; gap: .4rem; background: #f6f8f5; border: 1px solid #e3e8e0; color: #1d2a22;
       border-radius: 10px; padding: .3rem .7rem; margin: 0 .45rem .45rem 0; font-size: .88rem; font-weight: 600;}
.dot {width: .6rem; height: .6rem; border-radius: 50%; display: inline-block;}
.source {color: #7a8a80; font-size: .8rem; margin-top: .5rem;}

/* company badges */
.co {display: inline-block; border-radius: 6px; padding: .08rem .5rem; font-size: .75rem; font-weight: 700; color: #fff;}

/* passages */
.passhead {display: flex; justify-content: space-between; align-items: baseline; margin: .4rem 0 .4rem;}
.passhead .t {font-size: 1.05rem; font-weight: 700; color: inherit;}
.passhead .s {font-size: .8rem; color: #7a8a80;}
div[data-testid="stExpander"] details {border-radius: 12px; border: 1px solid #e3e8e0; background: #fff;}
div[data-testid="stExpander"] summary {font-weight: 600; color: #1d2a22;}
.passage {white-space: pre-wrap; font-size: .86rem; line-height: 1.6; color: #2b3a31; background: #f7f5ef;
          border-left: 4px solid #cfd8cc; border-radius: 8px; padding: .9rem 1rem; max-height: 340px; overflow-y: auto;}

/* how it works */
.steps {display: grid; grid-template-columns: repeat(4, 1fr); gap: .8rem;}
@media (max-width: 760px) {.steps {grid-template-columns: 1fr 1fr;}}
.step {background: #fff; border: 1px solid #e3e8e0; border-radius: 16px; padding: 1.1rem; color: #2b3a31; font-size: .9rem; line-height: 1.55;}
.step .num {display: inline-flex; width: 2rem; height: 2rem; border-radius: 10px; background: #e2f3e7; color: #17553a;
            font-weight: 800; align-items: center; justify-content: center; margin-bottom: .5rem;}
.step .h {display: block; font-weight: 700; color: #0f3324; margin-bottom: .3rem; font-size: 1rem;}
.flow {display: flex; flex-wrap: wrap; align-items: center; gap: .45rem; background: #0f3324; border-radius: 16px;
       padding: 1.1rem 1.2rem; margin: .4rem 0 1rem;}
.flow .box {background: rgba(255,255,255,.08); border: 1px solid rgba(255,255,255,.2); color: #eef3ec; border-radius: 10px;
            padding: .45rem .75rem; font-size: .84rem; font-weight: 600;}
.flow .box.hi {background: #ffd98a; color: #0f3324; border-color: #ffd98a;}
.flow .arrow {color: #9fc3aa; font-weight: 700;}

/* evaluation table */
.tbl {width: 100%; border-collapse: collapse; font-size: .92rem; color: #1d2a22;}
.tbl th {text-align: left; font-size: .74rem; letter-spacing: .08em; text-transform: uppercase; color: #5d6d64;
         padding: .6rem .8rem; border-bottom: 2px solid #e3e8e0;}
.tbl td {padding: .7rem .8rem; border-bottom: 1px solid #eef1ec;}
.tbl td.test {font-weight: 700; color: #0f3324; background: #f3f8f2;}
.foot {color: #7a8a80; font-size: .8rem; line-height: 1.6; margin-top: 2.8rem; border-top: 1px solid #e3e8e0; padding-top: 1rem;}
.foot a {color: #2a7a50;}
</style>
"""

COLOURS = {"klk_2025": "#1f7a4d", "ioi_2025": "#2563a8", "sdguthrie_2025": "#b7791f"}
DOTS = {"klk_2025": "🟢", "ioi_2025": "🔵", "sdguthrie_2025": "🟠"}


@st.cache_resource
def engine():
    """One loader for the whole app, shared by every visitor; it starts loading the moment the app wakes up."""
    return Engine()


@st.cache_resource
def daily_counter():
    return guard.DailyCounter()


def e(text):
    return html.escape(str(text))


def hero():
    chips = ["Hybrid search: BM25 + bge-small (RRF)", "Gemini, JSON replies", "Citations checked in code",
             "Refuses when the reports don't say"]
    st.markdown(f"""
<div class="hero">
  <div class="eyebrow">Retrieval-augmented generation · FY2025 annual reports</div>
  <h1>Ask the plantation annual reports</h1>
  <p>Ask about <b>KLK</b>, <b>IOI</b> or <b>SD Guthrie</b>. Each answer names the company and the printed page you
  can check, and the system refuses when the reports do not contain the answer.</p>
  <div>{''.join(f'<span class="chip">{e(c)}</span>' for c in chips)}</div>
  <div class="links" style="margin-top:1rem">
    <a class="primary" href="{content.REPO_URL}" target="_blank">View the code on GitHub</a>
    <a class="ghost" href="{content.NOTES_URL}" target="_blank">Engineering notes</a>
  </div>
</div>""", unsafe_allow_html=True)


def kpis():
    tiles = content.KPIS
    st.markdown('<div class="kpis">' + "".join(
        f'<div class="kpi"><div class="v">{v}</div><div class="l">{e(l)}</div></div>' for v, l in tiles) + "</div>",
        unsafe_allow_html=True)


STATUS = {
    "answered": ("ok", "Answered"),
    "not_stated": ("no", "Not stated in the reports"),
    "invalid": ("bad", "Answer withheld"),
}


def show_result(result, eng):
    css, label = STATUS[result["status"]]
    if result["status"] == "answered":
        answer = f'<div class="answer">{e(result["answer"])}</div>'
    elif result["status"] == "not_stated":
        answer = ('<div class="answer soft">The retrieved passages do not contain the answer, so the system refuses '
                  'instead of guessing.</div>')
    else:
        answer = ('<div class="answer soft">The model\'s reply failed the citation check, so it is not shown. '
                  'A wrong citation is treated as a wrong answer.</div>')
    cites = "".join(f'<span class="cite"><span class="dot" style="background:{COLOURS.get(c["company"], "#5d6d64")}">'
                    f'</span>{e(content.company(c["company"]))} · page {c["page"]}</span>' for c in result["citations"])
    source = ("Saved answer from my dev evaluation run, so no API call was made." if result.get("saved")
              else "Answered live by the pipeline.")
    st.markdown(f"""
<div class="card {css}">
  <span class="status {css}">{label}</span>
  <div class="question">{e(result["question"])}</div>
  {answer}
  <div>{cites}</div>
  <div class="source">{source}</div>
</div>""", unsafe_allow_html=True)

    if not eng.chunks_ready.wait(timeout=90) or eng.error:
        st.info("The retrieved passages will appear once the index has loaded.")
        return
    cited = {c["chunk_id"] for c in result["citations"]}
    st.markdown(f'''<div class="passhead"><span class="t">Retrieved passages</span>
<span class="s">Top {TOP_K} from hybrid search, in rank order. The model saw only these.</span></div>''',
                unsafe_allow_html=True)
    for rank, chunk_id in enumerate(result["retrieved"], 1):
        chunk = eng.by_id.get(chunk_id)
        if chunk is None:
            continue
        mark = "  ·  ✓ cited" if chunk_id in cited else ""
        title = f"{DOTS.get(chunk['company'], '⚪')}  #{rank}   {content.company(chunk['company'])} · {pages_label(chunk)}{mark}"
        with st.expander(title, expanded=bool(mark)):
            colour = COLOURS.get(chunk["company"], "#cfd8cc")
            st.markdown(f'<div class="passage" style="border-left-color:{colour}">{e(marked_text(chunk))}</div>',
                        unsafe_allow_html=True)
    st.caption("Passages are short excerpts of the companies' reports, shown with company and page so answers can be "
               "checked.")


def ask_live(question, eng):
    if not eng.ready.is_set():
        with st.spinner("Loading the search model. This happens once after the app wakes up (about 30 seconds)."):
            eng.ready.wait(timeout=300)
    if eng.error or eng.retriever is None:
        st.error(f"The index could not be loaded: {eng.error}")
        return None
    ask = guard.guarded_ask(st.session_state, daily_counter())
    try:
        with st.spinner("Searching the reports and asking Gemini..."):
            result = answer_question(question, eng.retriever, ask=ask)
    except guard.LimitReached as limit:
        if limit.kind == "visitor":
            st.warning(f"You have used your {guard.PER_VISITOR} live questions for this visit. The example questions "
                       "still work, and the code is on GitHub if you want to run it yourself.")
        else:
            st.warning("The demo has reached its daily limit of live questions (it runs on a free API quota). "
                       "Please try the example questions, or come back tomorrow.")
        return None
    except Exception as error:
        if getattr(error, "code", None) in (429, 503):
            st.warning("Gemini's free tier is busy right now. Please wait a minute and try again, "
                       "or click an example question.")
        else:
            st.error("Something went wrong while answering. Please try an example question.")
        return None
    result["question"] = question
    return result


def ask_tab(eng):
    examples = content.load_examples()
    if examples:
        st.markdown('<div class="section">Try an example</div>', unsafe_allow_html=True)
        cols = st.columns(3)
        for n, ex in enumerate(examples):
            if cols[n % 3].button(ex["label"], key=f"ex_{ex['id']}", width="stretch"):
                st.session_state.result = {**ex, "saved": True}

    st.markdown('<div class="section">Or ask your own question</div>', unsafe_allow_html=True)
    with st.form("ask", clear_on_submit=False, border=False):
        left_col, right_col = st.columns([5, 1])
        question = left_col.text_input("Your question", max_chars=guard.MAX_QUESTION_CHARS,
                                       label_visibility="collapsed",
                                       placeholder="e.g. What revenue did IOI report for FY2025?")
        sent = right_col.form_submit_button("Ask", type="primary", width="stretch")
        left = guard.remaining(st.session_state)
        status = ("Search model ready." if eng.ready.is_set() and not eng.error
                  else "Search model loading in the background.")
        st.caption(f"{status} You can ask {left} more live question{'s' if left != 1 else ''} in this visit. "
                   "Name a company (KLK, IOI or SD Guthrie) in your question.")

    if sent:
        problem = guard.check_question(question)
        if problem:
            st.warning(problem)
        else:
            result = ask_live(question.strip(), eng)
            if result:
                st.session_state.result = result

    if "result" in st.session_state:
        show_result(st.session_state.result, eng)


def how_tab():
    st.markdown('<div class="section">What happens when you ask</div>', unsafe_allow_html=True)
    steps = [
        ("Ingestion", "I parse the three PDFs with PyMuPDF, split two-page spreads and recover the <b>printed</b> "
         "page numbers by voting, so citations match the page a reader opens."),
        ("Chunking", "1,700 chunks of 1,200 characters with 150 overlap. Every line keeps its printed page."),
        ("Hybrid retrieval", "BM25 (keywords) and bge-small embeddings (meaning) each rank all chunks. Reciprocal "
         "rank fusion merges the two lists, and the top 10 go to the model."),
        ("Answer and check", "Gemini must reply in JSON with passage ids and pages. Code checks every citation "
         "against what was sent. If the passages do not contain the answer, it refuses."),
    ]
    st.markdown('<div class="steps">' + "".join(
        f'<div class="step"><span class="num">{n}</span><span class="h">{t}</span>{body}</div>'
        for n, (t, body) in enumerate(steps, 1)) + "</div>", unsafe_allow_html=True)

    st.markdown('<div class="section">Pipeline</div>', unsafe_allow_html=True)
    boxes = ["Question", "BM25 + dense search", "RRF fusion", "Top 10 chunks", "Gemini (JSON)",
             "Citation check in code", "Answer with pages, or refusal"]
    flow = '<span class="arrow">→</span>'.join(
        f'<span class="box{" hi" if b.startswith("Citation") else ""}">{b}</span>' for b in boxes)
    st.markdown(f'<div class="flow">{flow}</div>', unsafe_allow_html=True)
    st.markdown("""
<div class="section">Why it is built this way</div>

- **Page numbers first.** A citation is only useful if it points to the printed page, so I fixed page recovery
  before anything else.
- **Hybrid search.** Keyword search finds exact figures and names; embeddings find paraphrases. On my dev questions
  hybrid reached R@10 0.83, against 0.79 for BM25 and 0.69 for dense alone. BM25 is close because the reports are
  full of exact terms.
- **Refusing is a feature.** A confident wrong answer is worse than "Not stated in the reports".
- **Measured, not guessed.** Every choice was tested on a golden question set with a dev/test split, and the test
  split was run once on a frozen configuration. This demo uses that same configuration.
""", unsafe_allow_html=True)


def results_tab():
    st.markdown('<div class="section">Evaluation (numbers from the README)</div>', unsafe_allow_html=True)
    rows = "".join(f'<tr><td>{e(m)}</td><td>{e(d)}</td><td class="test">{e(t)}</td></tr>'
                   for m, d, t in content.RESULTS)
    st.markdown(f"""
<div class="card" style="border-left-width:1px">
<table class="tbl"><tr><th>Measure</th><th>Dev</th><th>Test (held out, run once)</th></tr>{rows}</table></div>""",
                unsafe_allow_html=True)
    st.markdown(content.JUDGE)
    st.markdown(f"""
- The golden set has 131 questions split into dev and test. I tuned only on dev and ran test once at the end.
- The test split is small (31 answerable, 4 unanswerable), so its numbers have wide uncertainty.
- Weak spots: comparison questions across companies, and small facts on corporate-information pages.

How each number was measured, and its limits, is in the [README]({content.README_URL}) and the
[engineering notes]({content.NOTES_URL}).
""")


def main():
    st.markdown(CSS, unsafe_allow_html=True)
    eng = engine()
    hero()
    kpis()
    tab_ask, tab_how, tab_results = st.tabs(["Ask", "How it works", "Evaluation"])
    with tab_ask:
        ask_tab(eng)
    with tab_how:
        how_tab()
    with tab_results:
        results_tab()
    st.markdown(f"""<div class="foot">Code under the MIT licence: <a href="{content.REPO_URL}">GitHub</a>.
The annual reports belong to KLK, IOI and SD Guthrie; this page shows short excerpts with company and page so answers
can be checked. Answers can be wrong: check the cited page. "{e(REFUSAL)}" means the retrieved passages did not
contain the answer.</div>""", unsafe_allow_html=True)


main()
