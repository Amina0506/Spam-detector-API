# Spam Detector API

A REST API that classifies messages as spam or legitimate messages.
Built with FastAPI and a machine learning model.

**Problem it solves:** identifies potentially unwanted or fraudulent messages before users interact with suspicious content.

- **Live API:** https://spam-detector-api-mdqe.onrender.com
- **Interactive API documentation (Swagger):** https://spam-detector-api-mdqe.onrender.com/docs

> The API is hosted on Render's free plan and may take approximately 50 seconds to respond after a period of inactivity.

## Endpoints

| Method | Path | Description |
|---|---|---|
| GET | `/` | Web interface |
| GET | `/api` | API information |
| GET | `/health` | Health check |
| POST | `/predict` | Classify one message |
| POST | `/predict/batch` | Classify up to 20 messages |

### Example request

```bash
curl -X POST https://<your-service>.onrender.com/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "WINNER! Claim your free prize now, click the link"}'
```

### Example response

```json
{ "is_spam": true, "probability": 0.912 }
```

### Batch example

```bash
curl -X POST https://<your-service>.onrender.com/predict/batch \
  -H "Content-Type: application/json" \
  -d '{"messages": [{"text": "Free prize, click here"}, {"text": "See you at lunch tomorrow"}]}'
```

### Errors

| Code | Meaning |
|---|---|
| 422 | Invalid input (empty text, longer than 1000 characters, batch larger than 20) |
| 429 | Rate limit exceeded |
| 401 | Missing/invalid `X-API-Key` (only if an API key is configured) |
| 503 | Model not available |

## Security

- **Input validation:** Pydantic enforces 1-1000 characters per text and max 20 messages per batch.
- **Rate limiting:** `slowapi`, per IP address (see table above).
- **Optional API key:** set the environment variable `API_KEY` and clients must send `X-API-Key`.
- **No secrets in the repository:** configuration via environment variables.
- **CORS:** only GET and POST with a limited set of headers.

## Run locally

```bash
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # Mac/Linux
pip install -r requirements.txt
python train.py              # creates model.joblib
uvicorn main:app --reload
```

Open http://127.0.0.1:8000/docs

## Tests

```bash
pytest -q
```

## Model and data

`train.py` trains a TF-IDF + logistic regression pipeline on `data/spam.csv`
(CSV with columns `text` and `label`, 1 = spam, 0 = ham).
The included dataset is a small, self-written sample (80 messages) so the project works out of the box.
For better accuracy, train on a larger dataset such as the SMS Spam Collection:
`python train.py --data path/to/your.csv`.

## Deploy (Render)

1. New Web Service, connect this repository.
2. Build command: `pip install -r requirements.txt`
3. Start command: `uvicorn main:app --host 0.0.0.0 --port $PORT`
4. Plan: Free. (`render.yaml` in this repo contains the same settings.)

