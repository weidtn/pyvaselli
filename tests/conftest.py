import os
import tempfile

# Tests must never read or write the real user data dir (~/.local/share/pyvaselli) or a PYVASELLI_PATH of the
# developer: give the whole session an empty user dir.
os.environ["XDG_DATA_HOME"] = tempfile.mkdtemp(prefix="pyvaselli-test-xdg-")
os.environ.pop("PYVASELLI_PATH", None)
