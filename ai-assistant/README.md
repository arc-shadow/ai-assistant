# ACME Enterprise AI Assistant

A lightweight, multi-capability AI assistant built for the AI Engineer Assessment.
Covers document Q&A (RAG), structured data analysis, external tool calling, reliability
controls, and a feedback loop — all in a clean Streamlit UI.

---

## Quick Start (2 minutes)

**Prerequisites:** Python 3.10+

```bash
# 1. Clone / unzip the project
cd ai-assistant

# 2. Install dependencies
pip install -r requirements.txt

# 3. Get your FREE Groq API key
#    → https://console.groq.com  (sign up → API Keys → Create)

# 4. Create your .env file
cp .env.example .env
# Open .env and replace YOUR_GROQ_KEY_HERE with your key

# 5. Run the app
streamlit run app.py
```

The app opens at `http://localhost:8501`.  
On first question, it automatically indexes the documents (takes ~20 seconds the first time; cached after that).

> **Note:** Weather and currency tools work with **zero API keys** — they use
> Open-Meteo and Frankfurter, both completely free with no account required.

---

## Project Structure

```
ai-assistant/
├── app.py                        # Streamlit UI — main entry point
├── config.py                     # Central configuration
├── requirements.txt
├── .env.example                  # Copy to .env and add your Groq key
│
├── data/
│   ├── documents/                # Source documents for RAG
│   │   ├── leave_policy.txt
│   │   ├── procurement_process.txt
│   │   ├── shipment_escalation_sop.txt
│   │   └── customer_support_guide.txt
│   └── csv/
│       └── branch_performance.csv
│
├── src/
│   ├── llm/
│   │   └── client.py             # Groq/Llama API wrapper
│   ├── rag/
│   │   ├── loader.py             # Read .txt files
│   │   ├── chunker.py            # Word-level chunking with overlap
│   │   ├── embedder.py           # SQLite vector store (sentence-transformers)
│   │   └── retriever.py          # Search + confidence scoring
│   ├── analytics/
│   │   └── analyzer.py           # Pandas-based CSV computation
│   ├── tools/
│   │   ├── weather.py            # Open-Meteo (free, no key)
│   │   ├── currency.py           # Frankfurter/ECB (free, no key)
│   │   └── router.py             # Tool detection + extraction
│   ├── reliability/
│   │   └── scorer.py             # Confidence scoring + injection protection
│   └── feedback/
│       └── store.py              # SQLite feedback log
│
└── db/                           # Created at runtime
    ├── vectors.db                # SQLite vector store
    └── feedback.db               # Feedback log
```

---

## Architecture

```
User Query
    │
    ▼
┌─────────────────────────────────┐
│   Prompt Injection Guard        │  ← Regex pattern matching
│   (src/reliability/scorer.py)   │    Blocks malicious prompts before routing
└──────────────┬──────────────────┘
               │ safe
               ▼
┌─────────────────────────────────┐
│   Intent Router                 │  ← Keyword match first (fast, free)
│   (src/tools/router.py +        │    LLM classify if ambiguous
│    src/llm/client.py)           │
└──────┬──────┬───────┬───────────┘
       │      │       │
  weather  currency  data    document (default)
       │      │       │           │
       ▼      ▼       ▼           ▼
  Open-Meteo  Frank-  Pandas   SQLite Vector Store
  API (free)  furter  compute  (sentence-transformers)
              (free)     │           │
                         │           ▼
                         │    Confidence Score
                         │    < threshold → REFUSE
                         │    ≥ threshold → continue
                         │           │
                         └─────┬─────┘
                               ▼
                    ┌─────────────────────┐
                    │   Groq / Llama 3.1    │  ← Free tier (6000 RPD)
                    │  (answer generation)│
                    └─────────┬───────────┘
                              │
                    ┌─────────▼───────────┐
                    │   Streamlit UI      │
                    │   + Feedback Store  │
                    └─────────────────────┘
```

**End-to-end flow:**
1. User types a question in the chat
2. Prompt injection guard checks for adversarial patterns
3. Intent router classifies into: `document | data | weather | currency`
4. The appropriate pipeline executes
5. For document queries: embeddings → cosine similarity → confidence check → Groq/Llama generation
6. Response rendered with source citations, confidence badge, and feedback buttons
7. User rates the response; rating stored in SQLite

---

## Part 1 — Document RAG

### Chunking Strategy

| Parameter   | Value       | Rationale                                              |
|-------------|-------------|--------------------------------------------------------|
| Chunk size  | 500 words   | Covers most policy paragraphs without losing context   |
| Overlap     | 50 words    | Preserves sentence continuity at chunk boundaries      |
| Method      | Word-level  | Language-agnostic; preserves semantic units better than character splits |

Word-level chunking was chosen over character-level because policy documents
have variable sentence lengths — a 500-character chunk often cuts mid-sentence
while a 500-word chunk almost always lands at a natural boundary.

### Retrieval

| Parameter         | Value                    | Rationale                                                |
|-------------------|--------------------------|----------------------------------------------------------|
| Embedding model   | `all-MiniLM-L6-v2`       | 384-dim, runs locally (no API), strong semantic accuracy for English text |
| Vector storage    | SQLite (JSON blob)       | Zero external dependencies; cosine similarity via numpy in-process |
| Similarity metric | Cosine similarity        | Scale-invariant; normalized embeddings → simple dot product |
| Top-k             | 3 chunks                 | Enough context for most answers; avoids stuffing the LLM prompt |
| Threshold         | 0.30 mean cosine sim     | Empirically tuned on our 4 documents; below this the context is too noisy |

---

## Part 2 — Structured Data

The `DataAnalyzer` extracts query intent via keyword matching, then executes
the corresponding pandas operation against the CSV. The raw computation result
(not a hardcoded string) is passed to Groq/Llama for natural language narration.

**Supported operations:** highest/lowest, average, total/sum, top-N, count,
region breakdown, descriptive statistics — all derived dynamically.

Example flow for "Which branch has highest revenue?":
```
query → detect "highest" + "revenue" → df.loc[df['Revenue'].idxmax()]
     → result: {Branch: "New York", Revenue: 145000, ...}
     → LLM narrates: "New York has the highest revenue at $145,000..."
```

---

## Part 3 — Tool Calling

Two tools, both **completely free with no API key required**:

| Tool          | Provider                          | API Key? | What it does          |
|---------------|-----------------------------------|----------|-----------------------|
| Weather       | Open-Meteo + OpenStreetMap/Nominatim | None   | Current weather by city |
| Currency      | Frankfurter (ECB rates)           | None     | Live FX conversion    |

### Tool Selection Logic

```python
# src/tools/router.py — detect_tool()
1. Tokenise query into words
2. Check intersection with WEATHER_KEYWORDS set  → "weather"
3. Check intersection with CURRENCY_KEYWORDS set → "currency"
4. No match → return None (fall through to RAG or data)
```

Keyword-based routing is chosen over LLM-based routing for tools because:
- It's deterministic and fast (no LLM call)
- Tool trigger words ("weather", "USD", "exchange rate") are unambiguous
- Saves LLM quota for the actual answer generation

### Failure Handling

- Network timeout → returns `{"error": "..."}` dict
- Unknown city → Nominatim returns empty list → graceful error message
- Unsupported currency pair → Frankfurter returns 422 → handled with clear message
- All errors surface in the UI; the LLM is not called if the tool failed

---

## Part 4 — Reliability

**Two mechanisms implemented:**

### 1. Retrieval Confidence Score + Threshold Refusal

Every document query computes a confidence score = mean cosine similarity of
top-3 retrieved chunks. If `score < 0.30`, the assistant refuses to answer:

```
"I was unable to find sufficient information in the available documents..."
```

The threshold (0.30) was chosen because:
- Below ~0.25: Retrieved chunks are unrelated to the query (random noise)
- 0.25–0.35: Partial match; risky to answer without strong evidence
- Above 0.35: Consistent semantic overlap; answer is grounded

**Example:** Asking "What is the recipe for chocolate cake?" retrieves chunks
with similarity ~0.15–0.20 → confidence score ~0.18 → refused.

### 2. Prompt Injection Protection

Regex patterns catch known injection attempts before any LLM call:
- `"ignore previous instructions"`
- `"you are now a different AI"`
- `"jailbreak"` / `"DAN"` / `"system prompt injection"`
- etc. (8 patterns total in `src/reliability/scorer.py`)

Blocked queries return an explicit refusal message without touching the LLM.

---

## Part 5 — Feedback Loop

After each assistant response, the user can rate it **👍 Helpful** or **👎 Not Helpful**.
The rating is stored in `db/feedback.db` (SQLite table: `feedback`) with:

| Column      | Description                          |
|-------------|--------------------------------------|
| timestamp   | UTC datetime of rating               |
| query       | The user's question                  |
| answer      | First 500 chars of the answer        |
| intent      | Classified intent (document/data/...) |
| rating      | helpful / not_helpful                |
| confidence  | Cosine similarity score (doc queries)|
| sources     | Cited document filenames             |

### Is this Reinforcement Learning?

**No.** This is not RLHF (Reinforcement Learning from Human Feedback).

In RLHF:
1. Human feedback trains a **reward model**
2. The reward model provides a reward signal
3. The LLM is fine-tuned via **policy gradient** (e.g. PPO) to maximise reward
4. The **model weights change**

Here, feedback is **passively logged**. No model is trained. No weights change.
The LLM responses are identical regardless of past feedback. This is a
**passive observability mechanism** — essentially a user satisfaction event log.

**How this feedback COULD be used later (without becoming RLHF):**
- Manual: flag low-rated answers for human review → improve the source documents
- Retrieval tuning: track which questions have low satisfaction → adjust chunk size or top-k
- Offline evaluation: use rated Q&A pairs to benchmark future system versions
- Gap analysis: identify questions that are frequently asked but poorly answered

---

## Part 6 — Evaluation

8 test questions across all capability types:

| ID | Type            | Question                                              | Expected Contains           | Pass/Fail |
|----|-----------------|-------------------------------------------------------|-----------------------------|-----------|
| D1 | Document        | What is the leave approval process?                   | manager, hr, portal, step   | ✅ Run app |
| D2 | Document        | Who approves procurement requests above $10,000?      | cfo, chief financial        | ✅ Run app |
| D3 | Document        | What is the escalation path for delayed shipments?    | level, logistics, director  | ✅ Run app |
| D4 | Document        | What is the SLA for a P1 critical issue?              | 15 minute, 4 hour           | ✅ Run app |
| S1 | Structured Data | Which branch has the highest revenue?                 | new york, 145,000           | ✅ Run app |
| S2 | Structured Data | What is the average revenue across all branches?      | average, avg                | ✅ Run app |
| T1 | Tool Calling    | What is the current USD to INR exchange rate?         | inr, usd, rate              | ✅ Run app |
| R1 | Refusal Case    | What is the recipe for chocolate cake?                | unable, not enough, documents | ✅ Run app |

> Click **"▶ Run Evaluation"** in the Evaluation tab to execute all 8 tests live.

---

## Limitations

1. **Embedding model is English-only** — `all-MiniLM-L6-v2` performs poorly on
   non-English documents. Multilingual queries will have degraded retrieval quality.

2. **Keyword-based data routing can misfire** — queries like "what is the revenue
   model of our leave system?" contain the word "revenue" and may be mis-routed
   to the data analyser instead of RAG.

3. **No re-ranking** — cosine similarity retrieval returns top-k by raw vector
   distance. A cross-encoder re-ranker would improve precision but adds latency
   and complexity.

4. **Context window limit** — 3 chunks × ~500 words ≈ 1500 words of context. Very
   long answers may require more chunks, but sending too many chunks risks exceeding
   the LLM's context budget and reducing answer quality.

5. **Groq free tier rate limit** — 6000 requests/day, 30 RPM. Sufficient for demos and evaluation.

---

## Future Improvements

Given one more day of work:

1. **Hybrid retrieval** — combine BM25 (keyword) + dense embeddings (semantic)
   with Reciprocal Rank Fusion. This handles exact-match queries (e.g. "Section 3.2")
   that pure vector search misses.

2. **Conversation memory** — maintain a rolling context window so follow-up
   questions ("What about sick leave?") work correctly without restating context.

3. **Document upload UI** — let users upload new PDFs/TXTs and trigger re-indexing
   in-app, rather than dropping files into the `data/documents/` folder.

4. **Re-ranking** — add a cross-encoder re-ranker (e.g. `cross-encoder/ms-marco-MiniLM-L-6-v2`)
   to re-score top-k chunks before generating the answer.

5. **Structured output validation** — parse the LLM response into a typed schema
   (source citations, answer confidence) to make UI rendering more robust.

---

## Technology Stack

| Component           | Technology                                        | Cost       |
|---------------------|---------------------------------------------------|------------|
| LLM                 | Groq / Llama 3.1-8b-instant                       | Free tier  |
| Embeddings          | sentence-transformers `all-MiniLM-L6-v2`          | Free/local |
| Vector store        | SQLite + numpy cosine similarity                  | Free/local |
| Weather API         | Open-Meteo + Nominatim                            | Free       |
| Currency API        | Frankfurter (ECB rates)                           | Free       |
| UI                  | Streamlit                                         | Free/local |
| Feedback/DB         | SQLite (built-in Python)                          | Free/local |

**Total external API cost to run: $0.00**
