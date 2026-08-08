"""Seed question bank keyed by curriculum day.

This is the reliability backbone (M1): even with the LLM unplugged the
interview runs end-to-end. Each question carries the keywords in
`expected_points` used by the heuristic evaluator fallback.

Tiers map to `difficulty`: 1 = foundational, 2 = working depth, 3 = challenge.
"""

from .schemas import PlannedQuestion, QType


def _derive_reason(qtype: str, difficulty: int, day_title: str) -> str:
    """Structured, debug-safe reason for a question (no hidden reasoning)."""
    verbs = {
        "OPEN": "Open-ended exploration",
        "CONCEPT": "Probe conceptual grounding",
        "DESIGN": "Test system design thinking",
        "TRADEOFF": "Surface engineering trade-off reasoning",
        "DEBUG": "Assess debugging methodology",
        "FOLLOWUP": "Follow up",
        "PROBE": "Probe depth",
        "SCAFFOLD": "Scaffold understanding",
        "CHALLENGE": "Challenge a claim",
    }
    level = {1: "foundational", 2: "working depth", 3: "challenge"}.get(difficulty, "working depth")
    return f"{verbs.get(qtype, 'Ask')} - {day_title} ({level})"


def _q(day: int, day_title: str, qtype: QType, difficulty: int, text: str, points: list[str], reason: str = "") -> PlannedQuestion:
    return PlannedQuestion(
        day=day, day_title=day_title, qtype=qtype, difficulty=difficulty,
        text=text, expected_points=points,
        reason=reason or _derive_reason(qtype, difficulty, day_title),
    )


def _bank() -> dict[int, list[PlannedQuestion]]:
    return {
        1: [
            _q(1, "VS Code & Python Environment Setup", "CONCEPT", 1,
               "Why is a virtual environment important for a Python project, and what does activating one actually do?",
               ["virtual environment", "dependencies", "isolat", "activate", "pip", "environment"]),
        ],
        2: [
            _q(2, "Local LLM & AI Coding Assistant Setup", "CONCEPT", 1,
               "You ran a model locally with Ollama. What are the trade-offs of running an LLM locally versus calling a hosted API?",
               ["local", "offline", "privacy", "latency", "hardware", "model size", "cost", "api"]),
        ],
        3: [
            _q(3, "First AI Project, React Frontend & GitHub", "OPEN", 2,
               "Walk me through the architecture of the first project you built - how did the React frontend talk to the FastAPI backend?",
               ["fastapi", "backend", "react", "frontend", "api", "endpoint", "fetch", "cors", "github", "deploy"]),
            _q(3, "First AI Project, React Frontend & GitHub", "DESIGN", 3,
               "If two users hit your FastAPI backend at once, what happens? What would you need to change to make it robust?",
               ["concurrency", "threads", "async", "uvicorn", "workers", "state", "stateless"]),
        ],
        4: [
            _q(4, "Reading & Processing Structured Data", "CONCEPT", 2,
               "How would you model plans and claims data, and what does a typical query to answer a healthcare question look like?",
               ["pandas", "sqlite", "sql", "schema", "table", "join", "normalize", "clean"]),
        ],
        5: [
            _q(5, "Reading & Processing Unstructured Data", "CONCEPT", 2,
               "What challenges come up when extracting text from scanned PDFs, and how would you handle them?",
               ["ocr", "tesseract", "pdfplumber", "scan", "image", "text extraction", "noise", "normalize"]),
        ],
        6: [
            _q(6, "Building the Knowledge Base", "CONCEPT", 2,
               "Why do you split long documents into chunks before building a knowledge base, and what makes a chunk good for retrieval?",
               ["chunk", "split", "retrieval", "metadata", "semantic", "size", "overlap", "context"]),
        ],
        7: [
            _q(7, "Embeddings Explained", "CONCEPT", 1,
               "Explain what an embedding is and why semantically similar texts end up close together in vector space.",
               ["vector", "embedding", "semantic", "distance", "cosine", "dimension", "similarity", "position"]),
            _q(7, "Embeddings Explained", "DESIGN", 2,
               "You embed chunks with a sentence-transformer model. How would you decide whether the embeddings are actually good?",
               ["visualize", "pca", "cluster", "similarity", "evaluate", "nearest neighbor", "semantic"]),
            _q(7, "Embeddings Explained", "TRADEOFF", 3,
               "If two embedding models gave you different results, how would you pick one? What metrics or experiments would guide you?",
               ["evaluate", "benchmark", "downstream", "retrieval", "recall", "cost", "dimension", "latency"]),
        ],
        8: [
            _q(8, "Vector Databases Overview", "CONCEPT", 1,
               "What is the role of a vector database in a RAG application, and how does it differ from a traditional SQL database?",
               ["vector database", "sql", "semantic", "similarity", "embedding", "index", "metadata", "query"]),
            _q(8, "Vector Databases Overview", "TRADEOFF", 2,
               "When would you choose a local Chroma database over a hosted Pinecone index?",
               ["local", "hosted", "scale", "cost", "latency", "privacy", "managed", "cloud"]),
        ],
        9: [
            _q(9, "Building & Populating the Vector Database", "DESIGN", 2,
               "Walk me through how you would index a knowledge base into a vector store, and why is storing metadata alongside vectors useful?",
               ["index", "chunk", "metadata", "filter", "embedding", "ids", "collection", "search"]),
        ],
        10: [
            _q(10, "Retrieval & Matching Engine", "DESIGN", 2,
               "Walk me through how you would design a query router that decides between SQL, vector search, and hybrid retrieval.",
               ["router", "sql", "vector", "hybrid", "structured", "semantic", "merge", "dedupe", "intent"]),
            _q(10, "Retrieval & Matching Engine", "DEBUG", 3,
               "A user asks a question and your retriever returns irrelevant chunks. How do you diagnose whether the problem is chunking, embeddings, or ranking?",
               ["chunk size", "embedding", "ranking", "score", "metadata filter", "recall", "query reformulation", "evaluate"]),
        ],
        11: [
            _q(11, "RAG End-to-End & LLM API Basics", "CONCEPT", 1,
               "Explain how RAG reduces hallucination compared to asking the model directly. What role does the prompt play?",
               ["rag", "hallucination", "retrieval", "context", "grounded", "grounding", "prompt", "sources"]),
            _q(11, "RAG End-to-End & LLM API Basics", "DESIGN", 2,
               "Walk me through the full RAG pipeline you built - from the user's question to the final answer.",
               ["retrieval", "chunks", "context", "prompt", "llm", "answer", "citations", "pipeline"]),
            _q(11, "RAG End-to-End & LLM API Basics", "DEBUG", 3,
               "Your RAG answer is confident but factually wrong. Where in the pipeline do you look first, and how do you confirm the fix?",
               ["retrieval", "grounding", "context", "prompt", "hallucination", "evaluate", "verify", "sources"]),
        ],
        12: [
            _q(12, "Prompt Engineering Fundamentals", "CONCEPT", 1,
               "What is the difference between zero-shot, few-shot, and chain-of-thought prompting, and when would you reach for each?",
               ["zero-shot", "few-shot", "chain-of-thought", "examples", "reasoning", "step", "tone"]),
            _q(12, "Prompt Engineering Fundamentals", "DESIGN", 2,
               "How would you systematically compare two system prompts to decide which one to ship?",
               ["evaluate", "dataset", "accuracy", "tone", "compliance", "a/b", "metrics", "test set"]),
        ],
        13: [
            _q(13, "Function Calling & Structured Outputs", "CONCEPT", 2,
               "Why would you use function calling in a chatbot, and how do you validate the structured outputs the model produces?",
               ["function calling", "tool", "schema", "pydantic", "validate", "json", "structured", "execution"]),
        ],
        14: [
            _q(14, "Fine-Tuning: Concepts & When to Use It", "TRADEOFF", 2,
               "When is fine-tuning more appropriate than prompt engineering or RAG? What problems does it solve that those don't?",
               ["fine-tuning", "style", "format", "domain", "behavior", "rag", "prompting", "when to use"]),
        ],
        15: [
            _q(15, "Fine-Tuning: Hands-On with LoRA & QLoRA", "CONCEPT", 3,
               "What is LoRA, and why is it more efficient than full fine-tuning of a large model?",
               ["lora", "adapter", "low rank", "parameters", "memory", "efficient", "weights", "qlora"]),
        ],
        16: [
            _q(16, "Chatbot Backend & API Integration", "DESIGN", 2,
               "How would you structure a /chat endpoint that combines retrieval, function calling, and LLM response generation?",
               ["endpoint", "fastapi", "retrieval", "function calling", "llm", "session", "request", "response", "async"]),
        ],
        17: [
            _q(17, "Chatbot Frontend Development", "CONCEPT", 2,
               "How do you maintain conversation history in the chat interface, and what does that mean for the backend?",
               ["history", "messages", "session", "frontend", "state", "backend", "context"]),
        ],
        18: [
            _q(18, "Full-Stack Integration & Streaming Responses", "DESIGN", 3,
               "How would you implement streaming responses, and what happens on the frontend if the stream gets interrupted mid-token?",
               ["streaming", "sse", "token", "incremental", "interrupt", "retry", "loading", "error handling"]),
        ],
        19: [
            _q(19, "Response Formatting & Rich Outputs", "CONCEPT", 2,
               "Why do citations matter in a chatbot answer, and how do you make sure a structured card is valid before displaying it?",
               ["citations", "source", "trust", "structured", "pydantic", "validate", "markdown", "display"]),
        ],
        20: [
            _q(20, "Conversation Memory & Context Management", "DESIGN", 3,
               "How would you manage conversation memory and token limits for a very long chat without losing important context?",
               ["summarization", "token limit", "context", "history", "truncate", "memory", "prioritize", "session"]),
        ],
        21: [
            _q(21, "Agentic Frameworks: LangChain Agents & Tool Use", "CONCEPT", 2,
               "Explain the ReAct pattern and how an agent decides which tool to call for a given query.",
               ["react", "reasoning", "acting", "tool", "thought", "action", "observation", "select"]),
            _q(21, "Agentic Frameworks: LangChain Agents & Tool Use", "DEBUG", 3,
               "Your agent keeps calling the wrong tool. How do you debug the reasoning trace, and what would you change?",
               ["trace", "reasoning", "prompt", "tool description", "fallback", "logs", "evaluate", "tool selection"]),
        ],
        22: [
            _q(22, "Multi-Agent Orchestration", "TRADEOFF", 2,
               "When would you use multiple specialized agents with a router instead of one general agent? What are the costs?",
               ["router", "specialized", "multi-agent", "latency", "complexity", "orchestration", "single agent", "trade-off"]),
            _q(22, "Multi-Agent Orchestration", "DESIGN", 3,
               "Design a router agent for a healthcare chatbot. How does it decide which specialist handles a question, and what happens if none match?",
               ["router", "intent", "specialist", "classification", "fallback", "delegate", "escalation", "healthcare"]),
        ],
        23: [
            _q(23, "Model Context Protocol (MCP)", "CONCEPT", 2,
               "What problem does MCP solve? Walk through how an MCP server exposes tools to an MCP-compatible client.",
               ["mcp", "protocol", "server", "client", "tool", "standardize", "integrate", "expose"]),
            _q(23, "Model Context Protocol (MCP)", "TRADEOFF", 3,
               "MCP standardizes tool access. Where would you draw the line between exposing something as an MCP tool versus building it into the application?",
               ["mcp", "tool", "standardization", "coupling", "security", "scope", "integration", "boundary"]),
        ],
        24: [
            _q(24, "Agentic Chatbot Integration", "DESIGN", 3,
               "In a production agentic pipeline, how do you handle retries, timeouts, and graceful failures when a tool call fails?",
               ["retry", "timeout", "error handling", "fallback", "resilience", "circuit breaker", "retry policy", "graceful"]),
        ],
        25: [
            _q(25, "Chatbot Evaluation & Testing", "CONCEPT", 2,
               "What metrics would you use to evaluate a chatbot's answers for accuracy and grounding, and how do you build the benchmark set?",
               ["accuracy", "grounding", "recall", "relevance", "dataset", "benchmark", "hallucination", "evaluate"]),
        ],
        26: [
            _q(26, "Performance Optimization & Cost Management", "DESIGN", 3,
               "How would you reduce token usage and latency in a RAG pipeline, and how do you measure the improvement?",
               ["tokens", "latency", "cache", "chunk size", "prompt size", "benchmark", "cost", "tiktoken", "optimize"]),
        ],
        27: [
            _q(27, "Security, Privacy & Guardrails", "CONCEPT", 2,
               "What is prompt injection, and how do you guard against it in a chatbot that has access to tools?",
               ["prompt injection", "guardrail", "sanitize", "input validation", "jailbreak", "tool", "permissions", "allowlist"]),
        ],
        28: [
            _q(28, "Docker & Kubernetes Deployment", "DESIGN", 2,
               "Walk me through containerizing the chatbot and deploying it to a Kubernetes cluster. What do health checks do there?",
               ["docker", "kubernetes", "container", "image", "health check", "readiness", "liveness", "deploy", "env vars"]),
        ],
        29: [
            _q(29, "Monitoring, Logging & Observability", "CONCEPT", 2,
               "What metrics would you monitor for a chatbot in production, and how would you surface them?",
               ["metrics", "latency", "error rate", "logging", "prometheus", "grafana", "dashboards", "traces", "observability"]),
        ],
        30: [
            _q(30, "Production Readiness & Final Testing", "DESIGN", 2,
               "What would be on your checklist before calling a chatbot 'production ready'?",
               ["testing", "e2e", "deployment", "monitoring", "security", "docs", "rollback", "load test"]),
        ],
        31: [
            _q(31, "Capstone Project & Final Demo", "OPEN", 2,
               "Walk me through the capstone system you built end to end - what it does, how it's architected, and the decisions you're most proud of.",
               ["architecture", "rag", "retrieval", "agents", "mcp", "deployment", "fastapi", "pipeline", "decisions"]),
        ],
    }


_QUESTIONS: dict[int, list[PlannedQuestion]] = _bank()


def get_for_day(day: int) -> list[PlannedQuestion]:
    return list(_QUESTIONS.get(day, []))


def pick(day: int, tier: str, used_indices: set[int] | None = None) -> PlannedQuestion | None:
    """Deterministically pick the best next question for a day.

    Prefers the highest unused difficulty available for the candidate tier:
    STRONG leans 3, MID leans 2, FOUNDATIONS leans 1.
    """
    pool = get_for_day(day)
    if not pool:
        return None
    used_indices = used_indices or set()
    available = [(i, q) for i, q in enumerate(pool) if i not in used_indices]
    if not available:
        return None
    preference = {"STRONG": [3, 2, 1], "MID": [2, 3, 1], "FOUNDATIONS": [1, 2, 3]}
    for diff in preference.get(tier, [2, 3, 1]):
        for i, q in available:
            if q.difficulty == diff:
                return q
    return available[0][1]


def all_days() -> list[int]:
    return sorted(_QUESTIONS.keys())
