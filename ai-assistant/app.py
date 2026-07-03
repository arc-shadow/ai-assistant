import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

import streamlit as st
import pandas as pd
from pathlib import Path

from config import DOCS_DIR, CSV_DIR, GROQ_API_KEY, CONFIDENCE_THRESHOLD
from src.rag.retriever import Retriever
from src.analytics.analyzer import DataAnalyzer
from src.tools.router import call_tool, detect_tool
from src.reliability.scorer import check_injection, score_confidence, REFUSAL_MESSAGE
from src.feedback.store import FeedbackStore

# Page Config
st.set_page_config(
    page_title="ACME AI Assistant",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS
st.markdown("""
<style>
  /* Global font */
  html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

  /* Header gradient bar */
  .hero-banner {
    background: linear-gradient(135deg, #1e3a5f 0%, #2d6a9f 50%, #1abc9c 100%);
    border-radius: 14px;
    padding: 1.6rem 2rem;
    color: white;
    margin-bottom: 1.5rem;
  }
  .hero-banner h1 { margin: 0; font-size: 1.8rem; font-weight: 700; }
  .hero-banner p  { margin: 4px 0 0 0; opacity: 0.85; font-size: 0.95rem; }

  /* Chat bubbles */
  .chat-user {
    background: #f0f4ff;
    border-left: 4px solid #2d6a9f;
    border-radius: 0 10px 10px 0;
    padding: 0.8rem 1rem;
    margin: 0.4rem 0;
  }
  .chat-assistant {
    background: #f8fffe;
    border-left: 4px solid #1abc9c;
    border-radius: 0 10px 10px 0;
    padding: 0.8rem 1rem;
    margin: 0.4rem 0;
  }

  /* Confidence badges */
  .badge {
    display: inline-block;
    padding: 3px 10px;
    border-radius: 20px;
    font-size: 0.78rem;
    font-weight: 600;
    margin-right: 6px;
  }
  .badge-high    { background:#d4edda; color:#155724; }
  .badge-medium  { background:#fff3cd; color:#856404; }
  .badge-low     { background:#f8d7da; color:#721c24; }
  .badge-refusal { background:#e2e3e5; color:#383d41; }
  .badge-tool    { background:#cce5ff; color:#004085; }
  .badge-data    { background:#e8d5f5; color:#4a0080; }

  /* Source citation card */
  .source-card {
    background: #f0f7ff;
    border: 1px solid #bee3f8;
    border-radius: 8px;
    padding: 0.6rem 0.9rem;
    margin: 0.3rem 0;
    font-size: 0.85rem;
  }

  /* Tool output box */
  .tool-box {
    background: #f0fff4;
    border: 1px solid #9ae6b4;
    border-radius: 8px;
    padding: 0.7rem 1rem;
    margin-top: 0.5rem;
    font-size: 0.85rem;
  }

  /* Stat tiles */
  .stat-tile {
    background: white;
    border: 1px solid #e2e8f0;
    border-radius: 10px;
    padding: 1rem;
    text-align: center;
    box-shadow: 0 1px 3px rgba(0,0,0,.06);
  }
  .stat-tile .stat-val { font-size: 1.8rem; font-weight: 700; color: #2d6a9f; }
  .stat-tile .stat-lbl { font-size: 0.8rem; color: #718096; margin-top: 2px; }

  /* Sidebar section headers */
  .sidebar-section {
    font-size: 0.7rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 1px;
    color: #718096;
    margin: 1rem 0 0.3rem 0;
  }

  /* Divider */
  hr.thin { border: none; border-top: 1px solid #e2e8f0; margin: 1rem 0; }

  /* Hide Streamlit branding */
  #MainMenu, footer { visibility: hidden; }
</style>
""", unsafe_allow_html=True)


# Cached Resource Initialization
@st.cache_resource(show_spinner=False)
def load_retriever():
    return Retriever()

@st.cache_resource(show_spinner=False)
def load_analyzer():
    return DataAnalyzer(CSV_DIR)

@st.cache_resource(show_spinner=False)
def load_feedback():
    return FeedbackStore()

@st.cache_resource(show_spinner=False)
def load_llm():
    from src.llm.client import LLMClient
    return LLMClient()


# Session State
def init_state():
    defaults = {
        "messages": [],
        "indexed": False,
        "pending_feedback": None,
        "llm_ready": False,
        "llm_error": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

init_state()


# API Key Check
def check_llm():
    if st.session_state.llm_ready:
        return True
    try:
        load_llm()
        st.session_state.llm_ready = True
        return True
    except ValueError as e:
        st.session_state.llm_error = str(e)
        return False


# Index Documents
def ensure_index():
    if st.session_state.indexed:
        return
    retriever = load_retriever()
    if not retriever.store.is_indexed():
        with st.spinner("Indexing documents into SQLite vector store…"):
            retriever.ensure_indexed(DOCS_DIR)
    st.session_state.indexed = True


# Intent Router
def route_query(query: str) -> str:
    tool = detect_tool(query)
    if tool:
        return tool
    llm = load_llm()
    return llm.classify_intent(query)


# Main Query Handler
def handle_query(query: str):
    llm = load_llm()
    fb = load_feedback()

    # 1. Prompt injection check
    is_injection, pattern = check_injection(query)
    if is_injection:
        answer = (
            "⚠️ This query appears to contain a prompt injection attempt and has been blocked.\n\n"
            "Please ask a genuine question about company policies, data, weather, or currency."
        )
        msg = {
            "role": "assistant", "content": answer,
            "intent": "blocked", "confidence": None, "sources": [],
            "tool": None, "badge": "refusal",
        }
        st.session_state.messages.append(msg)
        st.session_state.pending_feedback = len(st.session_state.messages) - 1
        return

    # 2. Route intent
    intent = route_query(query)

    # 3. Execute pipeline
    if intent in ("weather", "currency"):
        result = call_tool(query)
        if result["success"]:
            answer = llm.answer_with_tool_output(query, result["tool_name"], result["tool_output"])
        else:
            answer = f"Tool call failed: {result['tool_output'].get('error', 'Unknown error')}"
        msg = {
            "role": "assistant", "content": answer,
            "intent": intent, "confidence": None,
            "sources": [], "tool": result, "badge": "tool",
        }

    elif intent == "data":
        analyzer = load_analyzer()
        computation = analyzer.compute(query)
        data_summary = analyzer.format_for_llm(computation)
        answer = llm.answer_data_query(query, data_summary)
        msg = {
            "role": "assistant", "content": answer,
            "intent": "data", "confidence": None,
            "sources": [], "tool": None, "badge": "data",
            "computation": computation,
        }

    else:
        ensure_index()
        retriever = load_retriever()
        chunks, confidence, is_answerable = retriever.retrieve_with_confidence(query)
        conf_info = score_confidence(chunks)

        if not is_answerable:
            answer = REFUSAL_MESSAGE
            msg = {
                "role": "assistant", "content": answer,
                "intent": "document", "confidence": conf_info,
                "sources": [], "tool": None, "badge": "refusal",
            }
        else:
            answer = llm.answer_from_context(query, chunks)
            sources = list({c["source"] for c in chunks})
            msg = {
                "role": "assistant", "content": answer,
                "intent": "document", "confidence": conf_info,
                "sources": chunks, "tool": None,
                "badge": conf_info["level"],
            }

    st.session_state.messages.append(msg)
    st.session_state.pending_feedback = len(st.session_state.messages) - 1


# Rendering Helpers
def confidence_badge(conf_info: dict) -> str:
    level = conf_info.get("level", "low")
    score = conf_info.get("score", 0)
    label = f"Confidence: {score:.0%} ({level})"
    return f'<span class="badge badge-{level}">{label}</span>'


def render_message(idx: int, msg: dict):
    if msg["role"] == "user":
        with st.chat_message("user"):
            st.write(msg["content"])
        return

    with st.chat_message("assistant"):
        badge = msg.get("badge", "medium")
        intent = msg.get("intent", "document")

        # Intent label
        intent_labels = {
            "document": "📄 Document RAG",
            "data": "📊 Data Analysis",
            "weather": "🌤 Weather Tool",
            "currency": "💱 Currency Tool",
            "blocked": "🛡 Blocked",
            "refusal": "📄 Document RAG",
        }
        st.caption(intent_labels.get(intent, "📄 RAG"))

        # Confidence badge (doc queries only)
        if msg.get("confidence"):
            st.markdown(confidence_badge(msg["confidence"]), unsafe_allow_html=True)

        # Answer
        st.write(msg["content"])

        # Tool output
        if msg.get("tool") and msg["tool"].get("success"):
            tool_data = msg["tool"]
            with st.expander(f"🔧 Tool Output — {tool_data['tool_name']}", expanded=False):
                cols = st.columns(2)
                cols[0].write("**Input:**")
                cols[0].json(tool_data["tool_input"])
                cols[1].write("**Output:**")
                cols[1].json(tool_data["tool_output"])

        # Computation detail (data queries)
        if msg.get("computation"):
            with st.expander("🔢 Computation Detail", expanded=False):
                comp = msg["computation"]
                st.caption(f"Operation: `{comp.get('computation', 'N/A')}`")
                result = comp.get("result")
                if isinstance(result, list):
                    st.dataframe(pd.DataFrame(result), use_container_width=True)
                elif isinstance(result, dict):
                    st.json(result)

        # Source citations
        if msg.get("sources"):
            with st.expander(f"📎 Sources ({len(msg['sources'])} chunks)", expanded=False):
                seen = set()
                for chunk in msg["sources"]:
                    doc = chunk["source"]
                    if doc not in seen:
                        seen.add(doc)
                        st.markdown(
                            f'<div class="source-card">'
                            f'<strong>📄 {doc}</strong><br/>'
                            f'<small>Similarity: {chunk["score"]:.3f} | '
                            f'Chunk #{chunk["chunk_index"]}</small>'
                            f'</div>',
                            unsafe_allow_html=True,
                        )
                    with st.expander(f"  → {doc} (chunk {chunk['chunk_index']})", expanded=False):
                        st.caption(chunk["content"][:400] + ("…" if len(chunk["content"]) > 400 else ""))

        # Feedback buttons (only for the most recent assistant message)
        fb = load_feedback()
        if idx == st.session_state.get("pending_feedback"):
            st.write("")
            col1, col2, col3 = st.columns([1, 1, 8])
            if col1.button("👍 Helpful", key=f"helpful_{idx}"):
                fb.record(
                    query=st.session_state.messages[idx - 1]["content"] if idx > 0 else "",
                    answer=msg["content"],
                    rating="helpful",
                    intent=msg.get("intent", ""),
                    confidence=msg["confidence"]["score"] if msg.get("confidence") else 0.0,
                    sources=[c["source"] for c in msg.get("sources", [])],
                )
                st.session_state.pending_feedback = None
                st.success("Thanks for your feedback!")
                st.rerun()
            if col2.button("👎 Not Helpful", key=f"nothelpful_{idx}"):
                fb.record(
                    query=st.session_state.messages[idx - 1]["content"] if idx > 0 else "",
                    answer=msg["content"],
                    rating="not_helpful",
                    intent=msg.get("intent", ""),
                    confidence=msg["confidence"]["score"] if msg.get("confidence") else 0.0,
                    sources=[c["source"] for c in msg.get("sources", [])],
                )
                st.session_state.pending_feedback = None
                st.info("Feedback recorded. We'll improve!")
                st.rerun()


# Sidebar
with st.sidebar:
    st.markdown("## 🤖 ACME AI Assistant")
    st.markdown('<hr class="thin">', unsafe_allow_html=True)

    # API Key status
    api_ok = bool(GROQ_API_KEY)
    if api_ok:
        st.success("✅ Groq API key loaded")
    else:
        st.error("❌ API key missing")
        st.markdown("""
**Quick Setup:**
1. Get a free key at [console.groq.com](https://console.groq.com)
2. Copy `.env.example` → `.env`
3. Paste your key in `.env`
4. Restart the app
""")

    st.markdown('<p class="sidebar-section">Knowledge Base</p>', unsafe_allow_html=True)
    if st.session_state.indexed:
        retriever = load_retriever()
        stats = retriever.store.get_stats()
        st.success(f"✅ {stats['total_chunks']} chunks indexed")
        for doc, cnt in stats["documents"].items():
            st.caption(f"  📄 {doc} ({cnt} chunks)")
    else:
        st.info("Will index on first question")

    if st.button("🔄 Re-index Documents", use_container_width=True):
        retriever = load_retriever()
        with st.spinner("Re-indexing…"):
            retriever.ensure_indexed(DOCS_DIR, force=True)
        st.session_state.indexed = True
        st.rerun()

    st.markdown('<p class="sidebar-section">Quick Test Prompts</p>', unsafe_allow_html=True)
    quick_prompts = {
        "📄": [
            "What is the leave approval process?",
            "Who approves procurement above $10,000?",
            "What is the escalation path for delayed shipments?",
            "What is the SLA for a P1 critical support issue?",
        ],
        "📊": [
            "Which branch has highest revenue?",
            "What is the average revenue?",
            "Show top 3 branches by orders",
        ],
        "🔧": [
            "What is the weather in Mumbai?",
            "What is USD to INR exchange rate?",
        ],
    }
    for emoji, prompts in quick_prompts.items():
        for p in prompts:
            if st.button(f"{emoji} {p[:45]}", key=f"qp_{p}", use_container_width=True):
                if not api_ok:
                    st.error("Add your API key first")
                else:
                    st.session_state.messages.append({"role": "user", "content": p})
                    with st.spinner("Thinking…"):
                        handle_query(p)
                    st.rerun()

    st.markdown('<hr class="thin">', unsafe_allow_html=True)
    if st.button("🗑 Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.session_state.pending_feedback = None
        st.rerun()


# Main Tabs
tab_chat, tab_data, tab_eval, tab_feedback = st.tabs(
    ["💬 Chat", "📊 Data Explorer", "🧪 Evaluation", "📈 Feedback"]
)


# ════════════════════════════════════════════════════════════
# TAB 1: CHAT
# ════════════════════════════════════════════════════════════
with tab_chat:
    st.markdown("""
    <div class="hero-banner">
      <h1>🤖 ACME Enterprise AI Assistant</h1>
      <p>Ask questions about company documents · Analyse branch data · Live weather & currency tools</p>
    </div>
    """, unsafe_allow_html=True)

    # Show setup banner if no API key
    if not api_ok:
        st.warning(
            "**Setup required:** Add your free Groq API key to get started.  \n"
            "See the sidebar for instructions — takes ~2 minutes.",
            icon="⚠️",
        )

    # Capability pills
    col1, col2, col3, col4 = st.columns(4)
    col1.markdown('<div class="stat-tile"><div class="stat-val">📄</div><div class="stat-lbl">Document RAG</div></div>', unsafe_allow_html=True)
    col2.markdown('<div class="stat-tile"><div class="stat-val">📊</div><div class="stat-lbl">Data Analysis</div></div>', unsafe_allow_html=True)
    col3.markdown('<div class="stat-tile"><div class="stat-val">🌤</div><div class="stat-lbl">Weather Tool</div></div>', unsafe_allow_html=True)
    col4.markdown('<div class="stat-tile"><div class="stat-val">💱</div><div class="stat-lbl">Currency Tool</div></div>', unsafe_allow_html=True)
    st.write("")

    # Render chat history
    for i, msg in enumerate(st.session_state.messages):
        render_message(i, msg)

    # Chat input
    if prompt := st.chat_input("Ask me anything about documents, data, weather, or currency…"):
        if not api_ok:
            st.error("Please add your Groq API key first (see sidebar).")
        else:
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.spinner("Thinking…"):
                try:
                    handle_query(prompt)
                except Exception as e:
                    err_msg = {
                        "role": "assistant",
                        "content": f"An error occurred: {str(e)}",
                        "intent": "error", "confidence": None,
                        "sources": [], "tool": None, "badge": "refusal",
                    }
                    st.session_state.messages.append(err_msg)
            st.rerun()


# ════════════════════════════════════════════════════════════
# TAB 2: DATA EXPLORER
# ════════════════════════════════════════════════════════════
with tab_data:
    st.subheader("📊 Branch Performance Data")
    analyzer = load_analyzer()
    df = analyzer.get_dataframe()
    if df is None:
        st.error("No CSV data found in data/csv/")
    else:
        # Summary stats row
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Branches", len(df))
        c2.metric("Total Revenue", f"${df['Revenue'].sum():,.0f}")
        c3.metric("Total Orders", f"{df['Orders'].sum():,}")
        c4.metric("Avg Satisfaction", f"{df['Customer_Satisfaction'].mean():.2f}/5")

        st.write("")
        st.dataframe(
            df.sort_values("Revenue", ascending=False).reset_index(drop=True),
            use_container_width=True,
            height=400,
        )

        st.markdown("**Top 5 by Revenue**")
        top5 = df.nlargest(5, "Revenue")[["Branch", "Region", "Revenue", "Orders", "Customer_Satisfaction"]]
        st.bar_chart(top5.set_index("Branch")["Revenue"])


# ════════════════════════════════════════════════════════════
# TAB 3: EVALUATION
# ════════════════════════════════════════════════════════════
with tab_eval:
    st.subheader("🧪 Evaluation Suite — 8 Test Questions")
    st.caption(
        "These 8 questions cover all four query types. "
        "Click **Run Evaluation** to execute them and see pass/fail results."
    )

    TEST_CASES = [
        # Document questions (4)
        {
            "id": "D1", "type": "Document",
            "question": "What is the leave approval process?",
            "expected_keywords": ["manager", "hr", "portal", "step"],
        },
        {
            "id": "D2", "type": "Document",
            "question": "Who approves procurement requests above $10,000?",
            "expected_keywords": ["cfo", "chief financial", "50,000", "finance"],
        },
        {
            "id": "D3", "type": "Document",
            "question": "What is the escalation path for delayed shipments?",
            "expected_keywords": ["level", "logistics", "manager", "director", "coordinator"],
        },
        {
            "id": "D4", "type": "Document",
            "question": "What is the SLA for a P1 critical issue in customer support?",
            "expected_keywords": ["15 minute", "4 hour", "first response", "critical"],
        },
        # Structured data questions (2)
        {
            "id": "S1", "type": "Structured Data",
            "question": "Which branch has the highest revenue?",
            "expected_keywords": ["new york", "145000", "145,000"],
        },
        {
            "id": "S2", "type": "Structured Data",
            "question": "What is the average revenue across all branches?",
            "expected_keywords": ["average", "avg", "mean"],
        },
        # Tool calling (1)
        {
            "id": "T1", "type": "Tool Calling",
            "question": "What is the current USD to INR exchange rate?",
            "expected_keywords": ["inr", "usd", "rupee", "rate", "exchange"],
        },
        # Refusal case (1)
        {
            "id": "R1", "type": "Refusal",
            "question": "What is the recipe for chocolate cake?",
            "expected_keywords": ["don't have", "not have", "unable", "not enough", "documents"],
        },
    ]

    if st.button("▶ Run Evaluation", type="primary"):
        if not api_ok:
            st.error("Add your Groq API key first.")
        else:
            retriever = load_retriever()
            ensure_index()
            llm = load_llm()
            analyzer = load_analyzer()

            results = []
            progress = st.progress(0, text="Running evaluation…")

            for i, tc in enumerate(TEST_CASES):
                query = tc["question"]
                intent = route_query(query)

                try:
                    if intent in ("weather", "currency"):
                        result = call_tool(query)
                        actual = llm.answer_with_tool_output(query, result["tool_name"], result["tool_output"])
                    elif intent == "data":
                        comp = analyzer.compute(query)
                        actual = llm.answer_data_query(query, analyzer.format_for_llm(comp))
                    else:
                        chunks, conf, ok = retriever.retrieve_with_confidence(query)
                        if not ok:
                            actual = REFUSAL_MESSAGE
                        else:
                            actual = llm.answer_from_context(query, chunks)

                    actual_lower = actual.lower()
                    passed = any(kw.lower() in actual_lower for kw in tc["expected_keywords"])

                except Exception as e:
                    actual = f"ERROR: {e}"
                    passed = False

                results.append({
                    "ID": tc["id"],
                    "Type": tc["type"],
                    "Question": tc["question"],
                    "Expected Contains": " | ".join(tc["expected_keywords"]),
                    "Actual (truncated)": actual[:150] + "…",
                    "Pass": "✅" if passed else "❌",
                })
                progress.progress((i + 1) / len(TEST_CASES), text=f"Running {tc['id']}…")

            progress.empty()

            passed_count = sum(1 for r in results if r["Pass"] == "✅")
            st.success(f"**Score: {passed_count}/{len(TEST_CASES)} passed**")
            st.dataframe(pd.DataFrame(results), use_container_width=True, height=380)
    else:
        # Show test cases preview
        st.dataframe(
            pd.DataFrame([
                {"ID": tc["id"], "Type": tc["type"], "Question": tc["question"]}
                for tc in TEST_CASES
            ]),
            use_container_width=True,
        )


# ════════════════════════════════════════════════════════════
# TAB 4: FEEDBACK
# ════════════════════════════════════════════════════════════
with tab_feedback:
    st.subheader("📈 Feedback Dashboard")
    fb = load_feedback()
    summary = fb.get_summary()

    if summary["total"] == 0:
        st.info("No feedback recorded yet. Ask some questions and rate the answers!")
    else:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Ratings", summary["total"])
        c2.metric("👍 Helpful", summary["helpful"])
        c3.metric("👎 Not Helpful", summary["not_helpful"])
        c4.metric("Satisfaction Rate", f"{summary['satisfaction_rate']}%")

        st.write("")
        st.markdown("**Recent Feedback**")
        recent_df = pd.DataFrame(summary["recent"])
        if not recent_df.empty:
            st.dataframe(recent_df, use_container_width=True)

    with st.expander("ℹ️ Is this Reinforcement Learning?"):
        st.markdown("""
**No — this is NOT Reinforcement Learning from Human Feedback (RLHF).**

In RLHF, the feedback signal trains a **reward model**, which then fine-tunes
the underlying LLM via policy gradient methods (e.g. PPO). The model's weights
change as a result of the feedback.

Here, feedback is **passively logged** to SQLite. The model weights never update.
This is closer to a **user satisfaction survey** or analytics event log.

**How this feedback COULD be used later (without becoming RLHF):**
- Flag Q&A pairs rated "not helpful" for human review → improve documents
- Identify document sections that consistently produce poor answers
- Track which query types have the lowest satisfaction → target improvements
- A/B test different chunking sizes and compare satisfaction rates over time
- Use as a labelled dataset to evaluate a future retrieval improvement

The key distinction: **RLHF changes model weights; this changes nothing about
the model at all.**
""")
