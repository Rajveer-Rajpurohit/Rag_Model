# workflow/graph.py
import os
import time
from typing import TypedDict, List, Dict, Any, Optional
from langgraph.graph import StateGraph, END
from groq import Groq
import faiss
import json
from pathlib import Path
from rag.embedder import Embedder
from guardrails.guards import check_input_safety, evaluate_retrieval_evidence, validate_grounding

INDEX_PATH = Path("data/index/faiss_index.bin")
METADATA_PATH = Path("data/index/metadata.jsonl")

# Pipeline State


class RAGState(TypedDict):
    query: str
    transcript: str
    docs: List[Dict[str, Any]]
    answer: str
    sources: List[str]
    grounded: bool
    status: str
    error: Optional[str]
    stage_latencies: Dict[str, float]


class RAGPipeline:
    def __init__(self):
        self.embedder = Embedder()
        self.index = faiss.read_index(str(INDEX_PATH))

        self.metadata = []
        with open(METADATA_PATH, "r", encoding="utf-8") as f:
            for line in f:
                self.metadata.append(json.loads(line))

        self.groq_client = Groq(api_key=os.environ.get("GROQ_API_KEY", ""))
        self.graph = self._build_graph()

    def input_guard_node(self, state: RAGState) -> Dict[str, Any]:
        t0 = time.perf_counter()
        is_safe, reason = check_input_safety(state["query"])
        latency = (time.perf_counter() - t0) * 1000.0

        latencies = state.get("stage_latencies", {})
        latencies["input_guard"] = latency

        if not is_safe:
            return {
                "status": "rejected",
                "error": reason,
                "answer": "प्रश्न अमान्य या असुरक्षित है (Invalid or unsafe query).",
                "grounded": False,
                "stage_latencies": latencies
            }
        return {"status": "valid", "stage_latencies": latencies}

    def retrieve_node(self, state: RAGState) -> Dict[str, Any]:
        t0 = time.perf_counter()
        query_vec = self.embedder.encode_query(state["query"])
        scores, indices = self.index.search(query_vec, k=3)

        retrieved_docs = []
        for score, idx in zip(scores[0], indices[0]):
            if idx != -1 and idx < len(self.metadata):
                item = dict(self.metadata[idx])
                item["score"] = float(score)
                retrieved_docs.append(item)

        latency = (time.perf_counter() - t0) * 1000.0
        latencies = state["stage_latencies"]
        latencies["retrieval"] = latency
        return {"docs": retrieved_docs, "stage_latencies": latencies}

    def retrieval_guard_node(self, state: RAGState) -> Dict[str, Any]:
        t0 = time.perf_counter()
        has_evidence = evaluate_retrieval_evidence(
            state["docs"], min_score=0.50)
        latency = (time.perf_counter() - t0) * 1000.0

        latencies = state["stage_latencies"]
        latencies["retrieval_guard"] = latency

        if not has_evidence:
            return {
                "status": "abstained",
                "answer": "दी गई जानकारी में इस प्रश्न का उत्तर उपलब्ध नहीं है (No sufficient context found).",
                "grounded": False,
                "sources": [],
                "stage_latencies": latencies
            }
        return {"status": "has_evidence", "stage_latencies": latencies}

    def generate_node(self, state: RAGState) -> Dict[str, Any]:
        t0 = time.perf_counter()
        context_str = "\n".join(
            [f"[{d['chunk_id']}] {d['text']}" for d in state["docs"]])

        prompt = (
            f"Context:\n{context_str}\n\n"
            f"Question: {state['query']}\n\n"
            f"Instruction: Answer concisely in the language of the question strictly based on the context. "
            f"Include source IDs like [chunk_id] if applicable."
        )

        try:
            # Bounded retry pattern (2 attempts)
            for attempt in range(2):
                try:
                    response = self.groq_client.chat.completions.create(
                        model="llama3-70b-8192",  # Or available Groq model
                        messages=[{"role": "user", "content": prompt}],
                        temperature=0.1,
                        max_tokens=256
                    )
                    answer = response.choices[0].message.content
                    break
                except Exception as e:
                    if attempt == 1:
                        raise e
                    time.sleep(0.2)
        except Exception as e:
            return {
                "status": "error",
                "error": f"LLM Generation error: {str(e)}",
                "answer": "उत्तर उत्पन्न करने में त्रुटि हुई (Generation failed).",
                "grounded": False
            }

        latency = (time.perf_counter() - t0) * 1000.0
        latencies = state["stage_latencies"]
        latencies["generation"] = latency
        return {"answer": answer, "stage_latencies": latencies}

    def grounding_node(self, state: RAGState) -> Dict[str, Any]:
        t0 = time.perf_counter()
        is_grounded, matched_sources = validate_grounding(
            state["answer"], state["docs"])
        latency = (time.perf_counter() - t0) * 1000.0

        latencies = state["stage_latencies"]
        latencies["grounding"] = latency

        return {
            "grounded": is_grounded,
            "sources": matched_sources,
            "status": "success",
            "stage_latencies": latencies
        }

    def _build_graph(self):
        workflow = StateGraph(RAGState)

        workflow.add_node("input_guard", self.input_guard_node)
        workflow.add_node("retrieve", self.retrieve_node)
        workflow.add_node("retrieval_guard", self.retrieval_guard_node)
        workflow.add_node("generate", self.generate_node)
        workflow.add_node("grounding", self.grounding_node)

        workflow.set_entry_point("input_guard")

        def check_input_status(state: RAGState):
            return "end" if state["status"] == "rejected" else "retrieve"

        def check_retrieval_status(state: RAGState):
            return "end" if state["status"] == "abstained" else "generate"

        workflow.add_conditional_edges(
            "input_guard",
            check_input_status,
            {"retrieve": "retrieve", "end": END}
        )
        workflow.add_edge("retrieve", "retrieval_guard")
        workflow.add_conditional_edges(
            "retrieval_guard",
            check_retrieval_status,
            {"generate": "generate", "end": END}
        )
        workflow.add_edge("generate", "grounding")
        workflow.add_edge("grounding", END)

        return workflow.compile()

    def run(self, query: str, transcript: str = "") -> Dict[str, Any]:
        initial_state: RAGState = {
            "query": query,
            "transcript": transcript or query,
            "docs": [],
            "answer": "",
            "sources": [],
            "grounded": False,
            "status": "pending",
            "error": None,
            "stage_latencies": {}
        }
        return self.graph.invoke(initial_state)
