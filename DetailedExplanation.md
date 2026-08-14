## `main.py` — The API File

### The imports

```python
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from contextlib import asynccontextmanager
import joblib
import numpy as np
```

Think of imports like gathering your tools before starting work.

- **`FastAPI`** — the framework that turns your Python functions into API endpoints that anyone can call over the internet
- **`HTTPException`** — a special way to send error messages back to whoever called your API (e.g. "bad input", "server crashed")
- **`BaseModel, Field`** — tools for describing and validating what data your API is allowed to accept
- **`asynccontextmanager`** — a helper that lets you run setup/teardown code around your app (more on this below)
- **`joblib`** — loads your saved `.pkl` model file back into memory
- **`numpy`** — your model expects a numpy array as input, not a plain Python list

---

### The input schema

```python
class HouseFeatures(BaseModel):
    med_income: float = Field(..., gt=0, description="Median income in block")
    house_age: float = Field(..., ge=0)
    avg_rooms: float = Field(..., gt=0)
    ...
```

This is a **blueprint** of what data your API expects to receive.

`BaseModel` is from Pydantic, and it does two things automatically:
1. **Validates** — if someone sends a string where a float is expected, it rejects it before it ever reaches your model
2. **Documents** — FastAPI reads this and auto-generates the docs UI at `/docs`

`Field(...)` lets you add rules to each input:
- The `...` means the field is **required** (not optional)
- `gt=0` means "greater than 0" — so nobody can send a negative income
- `ge=0` means "greater than or equal to 0"

Without this, someone could send garbage data straight into your model and get garbage (or a crash) back. This is your **first line of defense**.

---

### Loading the model at startup

```python
model = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    model["predictor"] = joblib.load("model.pkl")
    print("Model loaded!")
    yield
    model.clear()
```

This is the **single most important pattern** in the whole file, and a very common interview question.

**Why not just do `model = joblib.load("model.pkl")` at the top?**

You could, and it would work — but the `lifespan` pattern is the "proper" FastAPI way because it gives you a clean place to load things when the app starts and clean them up when it stops.

Here's the mental model:

```
App starts → load model into memory → [handle thousands of requests] → App stops → clean up
                    ↑
            this happens ONCE
```

The `yield` keyword is the dividing line — everything before it runs on startup, everything after runs on shutdown.

`model = {}` is just a plain Python dictionary being used as a container to hold the loaded model so all your endpoints can access it. `model["predictor"]` is just storing the loaded model inside that dict.

---

### Creating the app

```python
app = FastAPI(title="House Price Predictor", lifespan=lifespan)
```

This one line creates your entire API application. `lifespan=lifespan` connects the startup/shutdown logic you wrote above to this app. `title` just labels it in the docs.

---

### The health endpoint

```python
@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": "predictor" in model}
```

`@app.get("/health")` is a **decorator** — it tells FastAPI "when someone sends a GET request to `/health`, run the function below."

This endpoint exists purely for **monitoring**. In production, systems like Kubernetes or AWS will ping `/health` every few seconds to check if your API is alive. If it returns an error, the system knows to restart your container.

It's a simple thing but skipping it signals inexperience to an interviewer.

---

### The prediction endpoint

```python
@app.post("/predict")
def predict(features: HouseFeatures):
```

`@app.post` means this endpoint accepts POST requests — the standard for sending data to a server (vs GET which is just for fetching).

`features: HouseFeatures` — FastAPI sees this type hint and automatically:
1. Reads the JSON from the incoming request body
2. Validates it against your `HouseFeatures` schema
3. Hands you a clean Python object

You didn't have to write any of that parsing logic yourself.

---

### Inside the prediction function

```python
    try:
        input_array = np.array([[
            features.med_income, features.house_age, ...
        ]])
        prediction = model["predictor"].predict(input_array)
        return {
            "predicted_price": round(float(prediction[0]) * 100000, 2),
            "unit": "USD"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
```

**`np.array([[...]])`** — your sklearn model expects a 2D array (rows × features), even for a single prediction. The double brackets `[[]]` create that shape. This is identical to what you'd do in a notebook.

**`model["predictor"].predict(...)`** — same `.predict()` you know from scikit-learn. Nothing new here.

**`prediction[0]`** — `.predict()` always returns an array even for one sample, so you grab the first (only) element.

**`float(...) * 100000`** — the California housing dataset's target is in units of $100k, so you convert it back to dollars.

**`try/except`** — if anything goes wrong inside (bad array shape, model error, etc.), instead of crashing with a Python traceback, you send back a clean error message with HTTP status code 500 (which means "server error"). This is how APIs communicate failures — via status codes, not Python exceptions.

---

## The Dockerfile

```dockerfile
FROM python:3.11-slim
```
Start from an official Python image. Think of it like choosing an OS. `slim` just means a smaller version without unnecessary extras.

```dockerfile
WORKDIR /app
```
All subsequent commands run inside the `/app` folder inside the container. Like doing `cd /app`.

```dockerfile
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
```
Copy the requirements file first, then install. **This order matters** — Docker caches each step. If you copy all your code first, any code change forces a full reinstall of packages. Copying requirements first means packages only reinstall when `requirements.txt` changes.

```dockerfile
COPY main.py .
COPY model.pkl .
```
Now copy the actual app code and model file.

```dockerfile
EXPOSE 8000
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
```
**`EXPOSE 8000`** — documents that this container listens on port 8000.

**`CMD`** — the command that runs when the container starts. `uvicorn` is the server that runs your FastAPI app. `main:app` means "in the file `main.py`, find the object called `app`". `--host 0.0.0.0` is critical — without it, the server only accepts connections from inside the container, and nothing from outside can reach it.

---

## The Big Picture

Here's how a request flows through the whole system:

```
Your laptop / a client
        |
        | POST /predict  (JSON with house features)
        ↓
   Docker container
        |
        ↓
   Uvicorn (the server — receives raw HTTP)
        |
        ↓
   FastAPI (routes to the right function, validates input)
        |
        ↓
   Your predict() function
        |
        ↓
   scikit-learn model (the same .predict() you know)
        |
        ↓
   JSON response back to the client
```

As a data scientist, your job used to end at the model. This project shows you understand how to take it the rest of the way to something a real user or system can call.