from fastapi import FastAPI

app = FastAPI(title="Dart-agnan API")

@app.get("/health")
def health():
    return {"status": "OK"}