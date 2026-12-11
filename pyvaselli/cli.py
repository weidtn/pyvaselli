"""pyvaselli-fit: automatic VASE layer fit of WVASE .dat files."""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")  # before numpy is imported; the grid is elementwise, BLAS threads don't help

import argparse  # noqa: E402
import logging  # noqa: E402
import sys  # noqa: E402
import traceback  # noqa: E402

from . import autofit  # noqa: E402
from .materials import load_material, material_files  # noqa: E402
from .stack import list_presets, load_stack, stack_files  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(prog="pyvaselli-fit", description=__doc__)
    ap.add_argument("files", nargs="*", metavar="FILE")
    ap.add_argument("--stack", default="pmma_on_eb_stack", help=f"preset ({', '.join(list_presets())}) or YAML file")
    ap.add_argument("--pmma", help="material YAML used as 'PMMA' (default: material PMMA from the search path)")
    ap.add_argument("--range", nargs=2, type=float, default=(100.0, 6000.0), metavar=("DMIN", "DMAX"),
                    help="grid range of the top-layer thickness in nm (default 100 6000)")
    ap.add_argument("--step", type=float, default=1.0, help="grid step in nm (default 1)")
    ap.add_argument("--minima", type=int, default=6, help="local grid minima kept (default 6)")
    ap.add_argument("--refine", type=int, default=4, help="minima refined by least squares (default 4)")
    ap.add_argument("--free", action="append", default=[], metavar="PARAM",
                    help="also fit PARAM, e.g. SiO2_top.d; 'n' = Cauchy A of the top layer (repeatable)")
    ap.add_argument("--cap-oxidation", action="store_true",
                    help="a-Si cap = 10 nm - 0.44*SiO2_top (top oxide free)")
    ap.add_argument("--calibrate", action="store_true",
                    help="fit Cauchy A,B,C + d of the top layer and write <stem>.material.yaml")
    ap.add_argument("--delta-mode", choices=autofit.DELTA_MODES, default="auto",
                    help="fit N,C (folded: Δ only known in 0..180) or N,C,S (full: retarder data); "
                         "auto = full if the header says AutoRetarder=1 or Δ lies outside 0..180 (default)")
    ap.add_argument("--wlmin", type=float, help="ignore data below this wavelength (nm)")
    ap.add_argument("--wlmax", type=float, help="ignore data above this wavelength (nm)")
    ap.add_argument("--out", default="results", help="output directory (default results/)")
    ap.add_argument("--list-materials", action="store_true", help="print name, kind and source file of every material")
    ap.add_argument("--list-stacks", action="store_true", help="print name, layers and source file of every preset")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")  # e.g. which user file overrides a default
    if a.list_materials:
        for name, path in sorted(material_files().items()):
            print(f"{name}\t{load_material(path)['kind']}\t{path}")
    if a.list_stacks:
        for name, path in sorted(stack_files().items()):
            st = load_stack(path)
            print(f"{name}\tstack ({' / '.join(L['material'] for L in st['layers'])} / {st['substrate']})\t{path}")
    if a.list_materials or a.list_stacks:
        return 0
    if not a.files:
        ap.error("no FILE given")
    failed = 0
    for path in a.files:
        try:
            res, data = autofit.run(path, a.stack, pmma=a.pmma, free_names=a.free, cap_ox=a.cap_oxidation,
                                    calibrate=a.calibrate, wlmin=a.wlmin, wlmax=a.wlmax, d_range=tuple(a.range),
                                    step=a.step, n_minima=a.minima, n_refine=a.refine,
                                    delta_mode=a.delta_mode)
            print(autofit.write_outputs(res, data, a.out), flush=True)
        except Exception:  # batch: report and continue with the next file
            failed += 1
            print(f"{path}: FAILED", file=sys.stderr)
            traceback.print_exc()
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
