"""Start FastAPI using the shared local environment configuration."""

import os
from pathlib import Path

import uvicorn
from alembic import command
from alembic.config import Config
from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")


if __name__ == "__main__":
    alembic_config = Config(str(PROJECT_ROOT / "backend" / "alembic.ini"))
    command.upgrade(alembic_config, "head")
    uvicorn.run(
        "app.main:app",
        host=os.getenv("INTELLIHIRE_API_HOST", "127.0.0.1"),
        port=int(os.getenv("INTELLIHIRE_API_PORT", "8001")),
    )
