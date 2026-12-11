"""Data paths (P03 item 4): bundled defaults ship in the wheel, user dirs / $PYVASELLI_PATH override them."""
import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest
import yaml

from pyvaselli import paths
from pyvaselli.materials import load_registry, material_files
from pyvaselli.stack import list_presets, load_stack

ROOT = Path(__file__).resolve().parents[1]
BUNDLED_MATERIALS = {"Si", "SiO2", "a-Si", "Cu", "Co", "Fe", "Mn", "CoFe", "IrMn", "PMMA", "Cauchy", "Constant"}

PROBE = """
import json, logging, os, pyvaselli
logging.basicConfig(level=logging.INFO)
from pyvaselli.materials import load_registry, material_files
from pyvaselli.stack import list_presets, load_stack
from pyvaselli.paths import save_dir
over = os.environ.pop("PYVASELLI_PATH")
r0, p0 = load_registry(), list_presets()
os.environ["PYVASELLI_PATH"] = over
r1 = load_registry()
print(json.dumps({"file": pyvaselli.__file__, "names": sorted(r0), "presets": p0, "A0": r0["PMMA"]["A"],
                  "A1": r1["PMMA"]["A"], "src1": str(material_files()["PMMA"]), "presets1": list_presets(),
                  "stack1": load_stack("pmma_on_si")["comment"], "save": str(save_dir("materials"))}))
"""


def write_overrides(d):
    pmma = dict(load_registry()["PMMA"], A=1.5, comment="user override")
    (d / "materials").mkdir(parents=True)
    (d / "stacks").mkdir()
    (d / "materials/my_pmma.yaml").write_text(yaml.safe_dump(pmma))
    (d / "stacks/pmma_on_si.yaml").write_text(yaml.safe_dump(load_stack("pmma_on_si") | {"comment": "override"}))


def test_search_path_override_in_process(tmp_path, monkeypatch):
    assert set(load_registry()) == BUNDLED_MATERIALS and set(list_presets()) == {"pmma_on_si", "pmma_on_eb_stack"}
    assert material_files()["PMMA"].parent == paths.BUNDLED / "materials"
    write_overrides(tmp_path / "over")
    monkeypatch.setenv("PYVASELLI_PATH", str(tmp_path / "over"))
    assert load_registry()["PMMA"]["A"] == 1.5
    assert material_files()["PMMA"] == tmp_path / "over/materials/my_pmma.yaml"
    assert load_stack("pmma_on_si")["comment"] == "override"
    assert paths.save_dir("stacks") == tmp_path / "over/stacks"  # first writable user dir
    monkeypatch.setenv("PYVASELLI_PATH", str(tmp_path / "missing" / "readonly"))
    os.chmod(tmp_path, 0o500)  # PYVASELLI_PATH dir not creatable -> XDG dir
    try:
        assert paths.save_dir("materials") == Path(os.environ["XDG_DATA_HOME"]) / "pyvaselli/materials"
    finally:
        os.chmod(tmp_path, 0o700)


def test_wheel_install_finds_bundled_data(tmp_path):
    """Non-editable install from a wheel, run from another cwd: bundled data found, PYVASELLI_PATH wins."""
    src = tmp_path / "src"
    shutil.copytree(ROOT / "pyvaselli", src / "pyvaselli", ignore=shutil.ignore_patterns("__pycache__"))
    for f in ("pyproject.toml", "README.md"):
        shutil.copy(ROOT / f, src)
    env = os.environ | {"PIP_NO_INDEX": "1", "PIP_NO_CACHE_DIR": "1", "PIP_DISABLE_PIP_VERSION_CHECK": "1"}
    site = tmp_path / "site"
    has_pip = subprocess.run([sys.executable, "-m", "pip", "--version"], capture_output=True).returncode == 0
    if has_pip:
        pip = [sys.executable, "-m", "pip", "-q"]
        subprocess.run(pip + ["wheel", "--no-deps", "--no-build-isolation", "-w", str(tmp_path / "wheel"), str(src)],
                       check=True, env=env, cwd=tmp_path)
    elif shutil.which("uv"):  # uv-managed venvs have no pip
        subprocess.run(["uv", "build", "--wheel", "--offline", "--no-build-isolation", "--python", sys.executable,
                        "-o", str(tmp_path / "wheel"), str(src)], check=True, env=env, cwd=tmp_path,
                       capture_output=True)
    else:
        pytest.skip("neither pip nor uv available to build a wheel")
    whl = next((tmp_path / "wheel").glob("*.whl"))
    names = zipfile.ZipFile(whl).namelist()
    assert "pyvaselli/data/materials/pmma_100gl.yaml" in names and "pyvaselli/data/stacks/pmma_on_si.yaml" in names
    zipfile.ZipFile(whl).extractall(site)  # a wheel install is an unzip (no deps, no scripts needed here)
    write_overrides(tmp_path / "over")
    (tmp_path / "elsewhere").mkdir()
    out = subprocess.run([sys.executable, "-c", PROBE], check=True, capture_output=True, text=True,
                         cwd=tmp_path / "elsewhere",
                         env=env | {"PYTHONPATH": str(site), "PYVASELLI_PATH": str(tmp_path / "over"),
                                    "XDG_DATA_HOME": str(tmp_path / "xdg")})
    r = json.loads(out.stdout)
    assert r["file"].startswith(str(site))  # really the wheel install, not the editable source tree
    assert set(r["names"]) == BUNDLED_MATERIALS and set(r["presets"]) == {"pmma_on_si", "pmma_on_eb_stack"}
    assert r["A0"] == 1.479618 and r["A1"] == 1.5 and r["src1"].endswith("over/materials/my_pmma.yaml")
    assert r["stack1"] == "override" and r["save"] == str(tmp_path / "over/materials")
    assert "overrides" in out.stderr  # override logged
