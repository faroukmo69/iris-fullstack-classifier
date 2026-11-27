# Iris Full-Stack Classifier

A full-stack Iris flower classifier: a **FastAPI** service that serves a trained
scikit-learn model, a **Streamlit** web UI to enter measurements, and
**PostgreSQL** inference logging, all runnable with a single Docker Compose command.

- **Inputs:** Sepal length, sepal width, petal length, and petal width in centimetres.
- **Classes:** Setosa, versicolor, and virginica.

| Class ID | Species    |
|---------:|------------|
| 0        | setosa     |
| 1        | versicolor |
| 2        | virginica  |

## Architecture

```
┌──────────────┐   POST /predict   ┌──────────────┐   INSERT   ┌──────────────────┐
│  ui          │ ────────────────▶ │  api         │ ─────────▶ │  db              │
│  Streamlit   │ ◀──────────────── │  FastAPI     │            │  postgres:16-    │
│  :8501       │   species name    │  :8000       │            │  alpine :5432    │
└──────────────┘                   └──────────────┘            └──────────────────┘
```

| Service | Description                                              | Port |
|---------|----------------------------------------------------------|------|
| `ui`    | Streamlit app for entering the 4 measurements            | 8501 |
| `api`   | FastAPI service exposing `POST /predict`                 | 8000 |
| `db`    | PostgreSQL 16 (Alpine) with a persistent volume `pgdata` | 5432 |

## Project structure

```
.
├── compose.yaml          # API + UI + PostgreSQL services
├── README.md
├── api/
│   ├── Dockerfile
│   ├── main.py           # FastAPI app + DB logging
│   ├── requirements.txt
│   ├── .env              # DATABASE_URL for the Compose PostgreSQL service
│   └── model/
│       └── iris_model.pkl
├── notebooks/
│   └── Iris_model.ipynb  # Notebook used to train the model
└── ui/
    ├── Dockerfile
    ├── app.py            # Streamlit app
    └── requirements.txt
```

## Configuration

`api/.env` holds the database connection string. Its values must match the
PostgreSQL settings in `compose.yaml`:

```env
DATABASE_URL=postgresql://postgres:postgres@db:5432/iris
```

| Setting  | `api/.env` | `compose.yaml` (`db` service) |
|----------|------------|-------------------------------|
| User     | `postgres` | `POSTGRES_USER: postgres`     |
| Password | `postgres` | `POSTGRES_PASSWORD: postgres` |
| Database | `iris`     | `POSTGRES_DB: iris`           |
| Host     | `db` (the Compose service name) | service `db` |

The UI reaches the API at `http://api:8000` (the Compose service name, not
`localhost`), set through the `API_URL` environment variable.

## Run the full stack

From the project root:

```bash
docker compose up --build
```

Then open:

- **UI:** <http://localhost:8501>
- **API docs (Swagger):** <http://localhost:8000/docs>

Stop the stack with `docker compose down`. Add `-v` to also delete the
database volume.

## Verify

### 1. UI prediction

1. Open <http://localhost:8501>.
2. Keep the defaults (`5.1, 3.5, 1.4, 0.2`) or enter your own measurements.
3. Click **Predict**. For the defaults you should see `Predicted species: setosa`.

### 2. API docs and direct API call

Open <http://localhost:8000/docs> and try `POST /predict`, or use curl:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"feature_array": [5.1, 3.5, 1.4, 0.2]}'
```

Example response:

```json
{
  "prediction": {
    "class_id": 0,
    "class_name": "setosa"
  }
}
```

### 3. Inference records in PostgreSQL

Every prediction is stored in the `inferences` table (created automatically at
API startup):

```bash
docker compose exec db psql -U postgres -d iris -c "SELECT * FROM inferences;"
```

Example output:

```
 id |       features        | prediction |          created_at
----+-----------------------+------------+-------------------------------
  1 | {5.1,3.5,1.4,0.2}     |          0 | 2026-11-27 20:00:00.000000+00
```

Table schema:

| Column       | Type          | Description                     |
|--------------|---------------|---------------------------------|
| `id`         | `SERIAL`      | Primary key                     |
| `features`   | `FLOAT8[]`    | The 4 input measurements        |
| `prediction` | `INT`         | Predicted class ID (0, 1, or 2) |
| `created_at` | `TIMESTAMPTZ` | Time of the prediction          |

## API reference

### `POST /predict`

**Request body**

```json
{ "feature_array": [sepal_length, sepal_width, petal_length, petal_width] }
```

Exactly 4 numbers, in centimetres, in that order.

**Response**

```json
{ "prediction": { "class_id": 0, "class_name": "setosa" } }
```

## Run services without Docker (optional)

**API**

```bash
cd api
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn main:app --reload
```

If `DATABASE_URL` is not set, the API still works but does not log predictions.
(For a local run, use `localhost` instead of `db` as the host.)

**UI**

```bash
cd ui
pip install -r requirements.txt
API_URL=http://localhost:8000 streamlit run app.py
# Windows PowerShell:
# $env:API_URL="http://localhost:8000"; streamlit run app.py
```

## Tech stack

Python 3.11 · FastAPI · scikit-learn (Logistic Regression) · Streamlit ·
PostgreSQL 16 · psycopg 3 · Docker Compose