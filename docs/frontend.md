# PoisonShield frontend

The React/TypeScript application lives in `frontend/`. It currently covers the
implemented ingestion, analytics, and preprocessing APIs. Model training is not
part of this frontend yet.

## Run locally

Start the FastAPI application from the repository root:

```bash
uvicorn main:app --reload
```

In another terminal:

```bash
cd frontend
npm install
npm run dev
```

Open the Vite URL shown in the terminal. During development, Vite proxies
`/datasets`, `/analytics`, and `/preprocessing` to `http://127.0.0.1:8000`.
Set `VITE_API_TARGET` before `npm run dev` to use a different backend host.
For a built deployment, set `VITE_API_BASE_URL` to the API origin at build time.
For separate frontend/API hosts, the API must permit the frontend origin with
CORS; alternatively serve both through a same-origin reverse proxy.

## Current workflow

1. Upload a CSV and provide a dataset name. The API validates and stores the
   source as read-only.
2. Choose a target column and classification/regression task.
3. The UI starts analytics, polls until the saved result is available, then
   requests preprocessing recommendations by dataset ID.
4. Review each feature recommendation. Approve or reject it, or expand the
   controls to change strategies. Strategy changes require an audit reason.
   Suggested column drops remain pending until explicitly approved.
5. Apply only after every feature has a decision. The current API fits the
   preprocessing pipeline on the training split and writes separate train and
   test outputs plus a serialized pipeline. It never overwrites the original
   dataset.

The output artifacts are currently available as server-side paths; the REST API
does not yet provide download endpoints. The frontend therefore reports those
paths but does not show non-functional download controls.
