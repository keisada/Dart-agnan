
from fastapi import FastAPI
from app.routers.analysis import router as analysis_router


app = FastAPI(
    title="Dart-Agnan API",
    description="Backend",
    version="1.0.0"
)

app.include_router(analysis_router)


@app.get("/")
def root():
    return {"message": "API runs"}


@app.get("/health")
def health():
    return {"status": "ok"}
