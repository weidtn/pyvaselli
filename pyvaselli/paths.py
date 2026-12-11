"""Where materials and stacks live. Search order (first hit wins, later dirs give the defaults):

1. ``$PYVASELLI_PATH`` (``os.pathsep``-separated dirs, each with ``materials/`` and/or ``stacks/``)
2. the user dir ``${XDG_DATA_HOME:-~/.local/share}/pyvaselli``
3. the defaults bundled with the package (``pyvaselli/data``, shipped in the wheel)

Saves go to the first writable user dir (1 or 2), never into the package.
"""
import logging
import os
from pathlib import Path

BUNDLED = Path(__file__).resolve().parent / "data"
log = logging.getLogger("pyvaselli")


def user_dirs():
    env = [Path(p).expanduser() for p in os.environ.get("PYVASELLI_PATH", "").split(os.pathsep) if p]
    xdg = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local/share") / "pyvaselli"
    return env + [xdg]


def search_dirs(kind):
    """``<dir>/<kind>`` for every dir in search order (kind = "materials" or "stacks")."""
    return [d / kind for d in user_dirs() + [BUNDLED]]


def save_dir(kind):
    """First writable user ``<dir>/<kind>`` (created if missing)."""
    for d in user_dirs():
        try:
            (d / kind).mkdir(parents=True, exist_ok=True)
        except OSError:
            continue
        if os.access(d / kind, os.W_OK):
            return d / kind
    raise OSError(f"no writable user dir for {kind} in {[str(d) for d in user_dirs()]}")


def find(kind, key):
    """{name: path} of every ``*.yaml`` in the search path; ``key(path)`` gives the name. A name found in an
    earlier dir overrides the same name in later dirs (logged)."""
    found = {}
    for d in search_dirs(kind):
        for p in sorted(d.glob("*.yaml")):
            name = key(p)
            if name in found:
                log.info("%s %r: using %s (overrides %s)", kind[:-1], name, found[name], p)
            else:
                found[name] = p
    return found
