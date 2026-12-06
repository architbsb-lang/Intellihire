"""Fresh-process smoke check for the active Streamlit script imports."""

import os
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_active_streamlit_entrypoint_imports_api_request_failure():
    # Running in a child process avoids a previously cached api_client module
    # masking an import problem in the same way a long-lived Streamlit process can.
    code = (
        "import runpy; "
        "runpy.run_path('streamlit_app/app.py', run_name='__main__')"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=PROJECT_ROOT,
        env=os.environ.copy(),
        capture_output=True,
        text=True,
        timeout=20,
    )

    assert result.returncode == 0, result.stderr
    assert "cannot import name 'APIRequestFailure'" not in result.stderr
