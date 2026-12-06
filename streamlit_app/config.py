"""Shared configuration for all Streamlit interfaces."""

import os
from pathlib import Path

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")

API_HOST = os.getenv("INTELLIHIRE_API_HOST", "127.0.0.1")
API_PORT = os.getenv("INTELLIHIRE_API_PORT", "8001")
API_URL = os.getenv(
    "INTELLIHIRE_API_URL",
    f"http://{API_HOST}:{API_PORT}",
).rstrip("/")
