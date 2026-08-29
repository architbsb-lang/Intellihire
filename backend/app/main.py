from fastapi import FastAPI

from .database import Base, engine
from .models import User


app = FastAPI(
    title="IntelliHire API",
    description="AI-powered recruitment decision-support platform",
    version="1.0.0"
)

Base.metadata.create_all(bind=engine)


@app.get("/")
def root():
    return {
        "message": "Welcome to IntelliHire API",
        "status": "running"
    }