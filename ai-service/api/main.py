
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Optional

app = FastAPI(
    title="CodeShield AI Security API",
    description="API for source-code vulnerability analysis",
    version="1.0.0"
)


class ScanRequest(BaseModel):
    code: str = Field(..., min_length=1)
    language: str = Field(default="c")
    filename: Optional[str] = None


@app.get("/")
def root():
    return {
        "project": "CodeShield",
        "message": "AI Security API is running"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "service": "CodeShield AI Service"
    }


@app.post("/scan")
def scan_code(request: ScanRequest):
    if len(request.code) > 500_000:
        raise HTTPException(
            status_code=413,
            detail="Source code exceeds the allowed size"
        )

    return {
        "status": "model_not_ready",
        "message": "The vulnerability detection model is not yet integrated.",
        "filename": request.filename,
        "language": request.language
    }
