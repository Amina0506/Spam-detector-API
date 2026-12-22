"""Spam Detector API - classifies a message as spam or not (ham)."""
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List
 
import joblib
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address
 
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("spam-api")
 
BASE_DIR = Path(__file__).resolve().parent
INDEX_FILE = BASE_DIR / "static" / "index.html"
MODEL_PATH = os.getenv("MODEL_PATH", "model.joblib")
API_KEY = os.getenv("API_KEY")  # optional: if set, clients must send header X-API-Key
MAX_TEXT_LENGTH = 1000
MAX_BATCH_SIZE = 20
 
limiter = Limiter(key_func=get_remote_address)
state = {"model": None}
 
 
@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        state["model"] = joblib.load(MODEL_PATH)
        logger.info("Model loaded from %s", MODEL_PATH)
    except Exception:
        logger.exception("Could not load model from %s", MODEL_PATH)
    yield
 
 
app = FastAPI(
    title="Spam Detector API",
    description="Send a message, get back whether it looks like spam.",
    version="1.0.0",
    lifespan=lifespan,
)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "X-API-Key"],
)
 
 
class Message(BaseModel):
    text: str = Field(min_length=1, max_length=MAX_TEXT_LENGTH, examples=["You won a free prize, click here!"])
 
 
class Batch(BaseModel):
    messages: List[Message] = Field(min_length=1, max_length=MAX_BATCH_SIZE)
 
 
class Prediction(BaseModel):
    is_spam: bool
    probability: float
 
 
def check_api_key(x_api_key: str = Header(default=None)) -> None:
    if API_KEY and x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid or missing API key")
 
 
def get_model():
    if state["model"] is None:
        raise HTTPException(status_code=503, detail="Model not available")
    return state["model"]
 
 
def predict_texts(texts: List[str]) -> List[Prediction]:
    probabilities = get_model().predict_proba(texts)[:, 1]
    return [Prediction(is_spam=bool(p > 0.5), probability=round(float(p), 3)) for p in probabilities]
 
 
@app.api_route("/", methods=["GET", "HEAD"], include_in_schema=False)
def interface():
    """Web interface to try the API in the browser."""
    return FileResponse(INDEX_FILE, media_type="text/html")
 
 
@app.get("/api")
def api_info():
    return {"name": "Spam Detector API", "docs": "/docs", "health": "/health", "predict": "POST /predict"}
 
 
@app.get("/health")
def health():
    return {"status": "ok" if state["model"] is not None else "model_not_loaded"}
 
 
@app.post("/predict", response_model=Prediction, dependencies=[Depends(check_api_key)])
@limiter.limit("10/minute")
def predict(request: Request, body: Message):
    result = predict_texts([body.text])[0]
    logger.info("predict spam=%s p=%.3f len=%d", result.is_spam, result.probability, len(body.text))
    return result
 
 
@app.post("/predict/batch", response_model=List[Prediction], dependencies=[Depends(check_api_key)])
@limiter.limit("5/minute")
def predict_batch(request: Request, body: Batch):
    results = predict_texts([m.text for m in body.messages])
    logger.info("batch of %d messages processed", len(results))
    return results