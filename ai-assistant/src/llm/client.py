import urllib3
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

import httpx
from groq import Groq
from config import GROQ_API_KEY, GROQ_MODEL


class LLMClient:
    """Groq / Llama client with corporate-proxy SSL bypass."""

    def __init__(self):
        if not GROQ_API_KEY:
            raise ValueError(
                "GROQ_API_KEY not set.\n"
                "Get a free key at https://console.groq.com\n"
                "Then copy .env.example → .env and paste it in."
            )
        self._client = Groq(api_key=GROQ_API_KEY, http_client=httpx.Client(verify=False))

    def generate(self, prompt: str, temperature: float = 0.2) -> str:
        return self._client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
        ).choices[0].message.content.strip()

    def classify_intent(self, query: str) -> str:
        prompt = f"""Classify this user query into exactly one category.
Categories:
- document: questions about company policies, procedures, SOPs, guides
- data: questions about numbers, statistics, revenue, orders, branches, rankings
- weather: questions about weather, temperature, forecast, climate
- currency: questions about exchange rates, currency conversion, forex
- unknown: anything else

Query: "{query}"

Reply with ONLY the category word. No explanation."""
        try:
            result = self.generate(prompt, temperature=0.0).lower().strip().split()[0]
            return result if result in ("document", "data", "weather", "currency") else "document"
        except Exception:
            return "document"

    def answer_from_context(self, query: str, context_chunks: list[dict]) -> str:
        context_text = "\n\n".join(
            f"[Source: {c['source']}]\n{c['content']}" for c in context_chunks
        )
        return self.generate(f"""You are a helpful enterprise AI assistant. Answer using ONLY the context below.
If the context does not contain enough information, say:
"I don't have enough information in the available documents to answer this question."

Context:
{context_text}

Question: {query}
Answer:""")

    def answer_data_query(self, query: str, data_summary: str) -> str:
        return self.generate(f"""You are a data analyst. Answer clearly using the computed results below.

Computed Data:
{data_summary}

Question: {query}
Answer:""")

    def answer_with_tool_output(self, query: str, tool_name: str, tool_output: dict) -> str:
        return self.generate(f"""A tool was called to answer the user's question. Use the output to give a clear answer.

Tool: {tool_name}
Output: {tool_output}

Question: {query}
Answer:""")
