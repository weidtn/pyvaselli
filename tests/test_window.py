"""P04: the main window is usable at small sizes (offscreen; the window is shown only inside these tests)."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CAL = str(ROOT / "testdata/pmma_anisol_100gl.dat")
SIZES = [(w, h) for w in (700, 900, 1100, 1280) for h in (520, 700, 800)]


@pytest.fixture(scope="module")
def gui():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PyQt6.QtGui", reason="Qt GUI libraries not available", exc_type=ImportError)
    sys.path.insert(0, str(ROOT))
    import gui
    with pytest.MonkeyPatch.context() as mp:
        def no_modal(*args, **kw):  # a modal box would hang the headless test
            raise AssertionError(f"unexpected message box: {args[1:]}")
        mp.setattr(gui.QtWidgets.QMessageBox, "warning", no_modal)
        mp.setattr(gui.QtWidgets.QMessageBox, "question", no_modal)
        gui.main_window.show()
        gui.app.processEvents()
        yield gui
        gui.main_window.hide()
        gui.main_window.resize(1280, 800)
        gui.splitter.setSizes([480, 800])
        gui.d_min_spin.setValue(100)
        gui.d_max_spin.setValue(6000)


def rect_in_window(gui, w):
    top_left = w.mapTo(gui.main_window, gui.QtCore.QPoint(0, 0))
    return gui.QtCore.QRect(top_left, w.size())


def set_size(gui, w, h):
    gui.main_window.resize(w, h)
    gui.app.processEvents()
    assert (gui.main_window.width(), gui.main_window.height()) == (w, h)  # minimum not raised by Qt


def test_minimum_size(gui):
    for s in (gui.main_window.minimumSizeHint(), gui.main_window.minimumSize()):
        assert s.width() <= 700 and s.height() <= 520, s


@pytest.mark.parametrize("w,h", SIZES)
def test_plots_visible_and_not_overlapped(gui, w, h):
    gui.splitter.setSizes([480, 800])
    set_size(gui, w, h)
    plot = rect_in_window(gui, gui.plot_widget)
    left = rect_in_window(gui, gui.controls_scroll)
    assert gui.plot_widget.width() > 350 and gui.plot_widget.height() >= 280
    assert gui.main_window.rect().contains(plot), (plot, gui.main_window.rect())
    assert not left.intersects(plot) and left.right() < plot.left()


def test_results_and_buttons_reachable_after_fit_at_900x700(gui):
    gui.splitter.setSizes([480, 800])
    set_size(gui, 900, 700)
    gui.load_data(CAL)
    gui.load_preset("pmma_on_si")
    gui.d_min_spin.setValue(800)
    gui.d_max_spin.setValue(950)
    gui.start_fit()
    gui.wait_for_fit()
    assert gui.fit_result is not None, gui.progress_label.text()
    gui.app.processEvents()
    for plot in (gui.plot_psi, gui.plot_delta):  # data + model for 3 angles each
        assert len(plot.listDataItems()) >= 6
    assert len(gui.plot_chi.listDataItems()) >= 2
    window = gui.main_window.rect()
    for w in (gui.plot_widget, gui.results_scroll):
        assert w.isVisible() and window.contains(rect_in_window(gui, w))
    assert gui.results_label.isVisible() and gui.results_scroll.widget() is gui.results_label
    assert gui.results_scroll.viewport().height() >= 50 and "χ²" in gui.results_label.text()
    for button in (gui.fit_button, gui.save_results_button):  # reachable by scrolling the control column
        gui.controls_scroll.ensureWidgetVisible(button)
        gui.app.processEvents()
        seen = button.visibleRegion().boundingRect()  # the column may be wider than the pane (horizontal scroll)
        assert seen.width() >= 80 and seen.height() == button.height()
        assert window.contains(seen.translated(button.mapTo(gui.main_window, gui.QtCore.QPoint(0, 0))))


def test_settings_round_trip(gui, tmp_path):
    ini = str(tmp_path / "gui.ini")
    Settings = gui.QtCore.QSettings
    set_size(gui, 777, 555)
    gui.splitter.setSizes([123, 640])
    gui.app.processEvents()
    sizes = gui.splitter.sizes()
    gui.save_settings(Settings(ini, Settings.Format.IniFormat))

    set_size(gui, 1000, 700)  # scramble, then restore in this window ...
    gui.splitter.setSizes([400, 590])
    gui.restore_settings(Settings(ini, Settings.Format.IniFormat))
    gui.app.processEvents()
    assert (gui.main_window.width(), gui.main_window.height()) == (777, 555)
    assert gui.splitter.sizes() == sizes

    code = (  # ... and in a freshly created window (new process)
        "import json, gui; from pyqtgraph.Qt import QtCore\n"
        f"gui.restore_settings(QtCore.QSettings({ini!r}, QtCore.QSettings.Format.IniFormat))\n"
        "gui.main_window.show(); gui.app.processEvents()\n"
        "print(json.dumps([gui.main_window.width(), gui.main_window.height(), gui.splitter.sizes()]))\n")
    env = os.environ | {"QT_QPA_PLATFORM": "offscreen", "PYTHONPATH": str(ROOT)}
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    assert json.loads(out.stdout.strip().splitlines()[-1]) == [777, 555, sizes]
