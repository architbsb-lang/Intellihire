"""Compatibility entry point; runs the authenticated primary Streamlit UI."""

from pathlib import Path
import runpy


runpy.run_path(str(Path(__file__).with_name("app.py")), run_name="__main__")
