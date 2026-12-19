"""Keep pytest away from the real output/ and reports/ folders.

app.main reads these variables when it is imported, so they are set here, before any
test module is collected, and the temporary folder is removed when the session ends.
"""
import os
import shutil
import tempfile

_TMP = tempfile.mkdtemp(prefix="neu_insight_test_")
os.environ["NEU_OUTPUT_DIR"] = os.path.join(_TMP, "output")
os.environ["NEU_REPORTS_DIR"] = os.path.join(_TMP, "reports")


def pytest_sessionfinish(session, exitstatus):
    shutil.rmtree(_TMP, ignore_errors=True)
