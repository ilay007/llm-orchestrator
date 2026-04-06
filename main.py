from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import List, Literal, Dict, Any
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, BaseMessage
import time
import uuid
import logging
from pythonjsonlogger import jsonlogger
from fastapi import Request
from prometheus_client import Counter, Histogram, Gauge, generate_latest, CONTENT_TYPE_LATEST, CollectorRegistry
from fastapi.responses import Response
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from config import settings
import os
from langchain_ollama import ChatOllama


app = FastAPI(title="LLM Orchestrator (Ollama)")

os.makedirs("static", exist_ok=True)
app.mount("/static", StaticFiles(directory="static"), name="static")

REGISTRY = CollectorRegistry(auto_describe=True)


logger = logging.getLogger("orchestrator")
logger.setLevel(logging.INFO)

handler = logging.StreamHandler()
handler.setFormatter(jsonlogger.JsonFormatter("%(asctime)s %(levelname)s %(message)s"))
logger.addHandler(handler)



REQUESTS_TOTAL = Counter(
    "orchestrator_requests_total",
    "Total number of requests",
    ["endpoint", "method", "status"],
    registry=REGISTRY,
)

REQUEST_LATENCY = Histogram(
    "orchestrator_request_latency_seconds",
    "Request latency in seconds",
    ["endpoint", "method"],
    registry=REGISTRY,
)

LLM_LATENCY = Histogram(
    "orchestrator_llm_latency_seconds",
    "LLM invocation latency in seconds",
    ["model", "mode"],
    registry=REGISTRY,
)

LLM_ERRORS_TOTAL = Counter(
    "orchestrator_llm_errors_total",
    "Total LLM errors",
    ["model", "mode", "error_type"],
    registry=REGISTRY,
)

INFLIGHT = Gauge(
    "orchestrator_inflight_requests",
    "Number of in-flight requests",
    registry=REGISTRY,
)


@app.get("/metrics")
def metrics():
    return Response(generate_latest(REGISTRY), media_type=CONTENT_TYPE_LATEST)

@app.get("/")
def index():
    return FileResponse("static/index.html")

@app.middleware("http")
async def metrics_and_logging_middleware(request: Request, call_next):
    start = time.perf_counter()
    INFLIGHT.inc()

    request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
    request.state.request_id = request_id

    status_code = 500
    try:
        response = await call_next(request)
        status_code = response.status_code
        return response
    finally:
        INFLIGHT.dec()
        elapsed = time.perf_counter() - start

        endpoint = request.url.path
        method = request.method

        REQUESTS_TOTAL.labels(endpoint=endpoint, method=method, status=str(status_code)).inc()
        REQUEST_LATENCY.labels(endpoint=endpoint, method=method).observe(elapsed)

        logger.info("request",
                    extra={
                        "request_id": request_id,
                        "method": method,
                        "path": endpoint,
                        "status": status_code,
                        "latency_s": round(elapsed, 4),
                    })



class SessionStore:
    def __init__(self):
        self._db: Dict[str, List[BaseMessage]] = {}

    def get_history(self, session_id: str) -> List[BaseMessage]:
        return self._db.get(session_id, []).copy()

    def append_messages(self, session_id: str, messages: List[BaseMessage]) -> None:
        hist = self._db.get(session_id, [])
        hist.extend(messages)
        # простое окно истории (лучше делать обрезку по токенам)
        self._db[session_id] = hist[-80:]

STORE = SessionStore()

class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str

class ChatRequest(BaseModel):
    session_id: str
    messages: list[ChatMessage]
    model: str | None = None
    temperature: float | None = None


class ChatResponse(BaseModel):
    session_id: str
    answer: str
    used_model: str


def make_llm(model: str | None, temperature: float | None) -> ChatOllama:
    return ChatOllama(
        model=model or settings.DEFAULT_LLM_MODEL,
        temperature=temperature if temperature is not None else settings.DEFAULT_TEMPERATURE,
        base_url=settings.OLLAMA_BASE_URL,
    )



def to_lc_messages(msgs: List[ChatMessage]) -> List[BaseMessage]:
    out: List[BaseMessage] = []
    for m in msgs:
        if m.role == "system":
            out.append(SystemMessage(content=m.content))
        elif m.role == "user":
            out.append(HumanMessage(content=m.content))
        else:
            out.append(AIMessage(content=m.content))
    return out

SYSTEM_PROMPT = "Ты полезный ассистент. Учитывай историю диалога."

@app.get("/config")
def get_config():
    return {
        "default_model": settings.DEFAULT_LLM_MODEL,
        "default_temperature": settings.DEFAULT_TEMPERATURE,
        "ollama_base_url": settings.OLLAMA_BASE_URL,
        "env": settings.ENV,
    }



@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest, request: Request):
    history = STORE.get_history(req.session_id)
    new_msgs = to_lc_messages(req.messages)
    



    llm = make_llm(req.model, req.temperature)
    prompt = [SystemMessage(content=SYSTEM_PROMPT)] + history + new_msgs

    llm_start = time.perf_counter()
    try:
        res = await llm.ainvoke(prompt)
        answer = res.content
    except Exception as e:
        LLM_ERRORS_TOTAL.labels(model=req.model, mode="chat", error_type=type(e).__name__).inc()
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        llm_elapsed = time.perf_counter() - llm_start
        LLM_LATENCY.labels(model=req.model, mode="chat").observe(llm_elapsed)
        logger.info("llm_call", extra={
            "request_id": getattr(request.state, "request_id", None),
            "session_id": req.session_id,
            "model": req.model,
            "mode": "chat",
            "llm_latency_s": round(llm_elapsed, 4),
        })

    STORE.append_messages(req.session_id, new_msgs + [AIMessage(content=answer)])
    logger.info("chat_complete", extra={
        "request_id": getattr(request.state, "request_id", None),
        "session_id": req.session_id,
        "input_len": len(new_msgs),
        "output_len": len(answer),
    })
    try:
        res = ChatResponse(session_id=req.session_id, answer=answer, used_model=req.model)
        return res
    except Exception as e:
        logger.error("response_model_error", extra={
            "request_id": getattr(request.state, "request_id", None),
            "session_id": req.session_id,
            "error": str(e),
        })
        raise HTTPException(status_code=500, detail="Internal Server Error")
    



@app.get("/history/{session_id}")
def history(session_id: str):
    # удобно для дебага
    hist = STORE.get_history(session_id)
    return {
        "session_id": session_id,
        "messages": [{"type": m.type, "content": m.content} for m in hist]
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
