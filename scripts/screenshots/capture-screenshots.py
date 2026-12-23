#!/usr/bin/env python3
"""Automated screenshot capture for Ozen desktop documentation.

Mirrors ozen-web's Playwright-based screenshot system but uses PyQt6's
widget.grab() for the desktop app.  Reads screenshot-config.json and
produces PNGs in docs-src/screenshots/.

Usage:
    python scripts/screenshots/capture-screenshots.py [--only NAME] [--list]

Requires a display (real or virtual).  For headless servers:
    QT_QPA_PLATFORM=offscreen python scripts/screenshots/capture-screenshots.py
    # or with Xvfb:
    xvfb-run python scripts/screenshots/capture-screenshots.py
"""

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

# Ensure ozen package is importable
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

CONFIG_FILE = SCRIPT_DIR / "screenshot-config.json"
OUTPUT_DIR = PROJECT_ROOT / "docs-src" / "screenshots"


def expand_path(p: str) -> str:
    """Expand ~ and env vars in a path."""
    return str(Path(os.path.expanduser(os.path.expandvars(p))).resolve())


def process_events(app, ms=100):
    """Process Qt events for a duration (ms)."""
    from PyQt6.QtCore import QEventLoop, QTimer
    loop = QEventLoop()
    QTimer.singleShot(ms, loop.quit)
    loop.exec()


def wait_for_analysis(win, timeout_ms=60000):
    """Wait until the view's spectrogram and features are drawn."""
    deadline = time.time() + timeout_ms / 1000.0
    while win.review_analysis_busy() and time.time() < deadline:
        process_events(None, 100)


def execute_action(win, app, action):
    """Execute a single action from the screenshot config."""
    action_type = action["type"]

    if action_type == "wait":
        process_events(app, action["ms"])

    elif action_type == "loadAudio":
        path = expand_path(action["file"])
        win._load_audio_file(path)
        process_events(app, 500)

    elif action_type == "loadTextGrid":
        path = expand_path(action["file"])
        win._import_textgrid_file(path)
        process_events(app, 200)

    elif action_type == "zoom":
        win._waveform.setXRange(action["start"], action["end"], padding=0)
        process_events(app, 200)

    elif action_type == "showOverlays":
        # Exactly these (keys of ozen/visualization/overlays.json)
        for key in win._overlay_bar.visible():
            win._overlay_bar.set_visible(key, key in action["overlays"])
        process_events(app, 100)

    elif action_type == "setFormantMethod":
        if hasattr(win, "_formant_method_combo"):
            win._formant_method_combo.setCurrentText(action["method"])
            process_events(app, 100)

    elif action_type == "setAmp":
        if hasattr(win, "_amp_slider"):
            win._amp_slider.setValue(int(action["value"] * 100))
            process_events(app, 100)

    elif action_type == "setCursor":
        t = action["time"]
        win._spectrogram.set_cursor_position(t)
        win._waveform.set_cursor_position(t)
        if hasattr(win, '_annotation_editor'):
            win._annotation_editor.set_cursor_position(t)
        process_events(app, 100)

    elif action_type == "setSelection":
        win._spectrogram.set_selection(action["start"], action["end"])
        process_events(app, 100)

    elif action_type == "addDataPoint":
        t = action["time"]
        freq = action["frequency"]
        win._spectrogram._add_data_point(t, freq)
        process_events(app, 100)

    else:
        print(f"  Warning: unknown action type '{action_type}'")


def capture_screenshot(win, app, config_entry):
    """Capture a single screenshot based on config entry."""
    from PyQt6.QtCore import QRect

    capture_target = config_entry.get("capture", "window")
    clip = config_entry.get("clip")

    if capture_target == "dialog":
        # Grab the most recently opened dialog
        dialog = getattr(win, "_current_dialog", None)
        if dialog is None:
            # Fall back to finding any visible dialog
            from PyQt6.QtWidgets import QDialog
            for widget in app.topLevelWidgets():
                if isinstance(widget, QDialog) and widget.isVisible():
                    dialog = widget
                    break
        if dialog is None:
            print(f"  Warning: no dialog found for capture")
            return None
        pixmap = dialog.grab()
    elif capture_target.startswith("widget:"):
        widget_name = capture_target.split(":", 1)[1]
        widget = getattr(win, f"_{widget_name}", None)
        if widget is None:
            print(f"  Warning: widget '_{widget_name}' not found")
            return None
        pixmap = widget.grab()
    else:
        # Default: grab the full window
        pixmap = win.grab()

    # Apply clipping if specified
    if clip:
        rect = QRect(clip["x"], clip["y"], clip["width"], clip["height"])
        pixmap = pixmap.copy(rect)

    return pixmap


def run_screenshot(win, app, entry):
    """Execute actions and capture one screenshot."""
    name = entry["name"]
    print(f"  Capturing: {name}", flush=True)

    # Execute action sequence
    for action in entry.get("actions", []):
        execute_action(win, app, action)

    process_events(app, 300)
    wait_for_analysis(win)
    process_events(app, 200)

    # Capture
    pixmap = capture_screenshot(win, app, entry)
    if pixmap is None:
        return False

    # Save
    output_path = OUTPUT_DIR / f"{name}.png"
    if not pixmap.save(str(output_path), "PNG"):
        print(f"  Error: failed to save {output_path}")
        return False

    print(f"  Saved: {output_path} ({pixmap.width()}x{pixmap.height()})", flush=True)
    return True


def main():
    parser = argparse.ArgumentParser(description="Capture Ozen screenshots")
    parser.add_argument("--only", help="Capture only this screenshot (by name)")
    parser.add_argument("--list", action="store_true", help="List available screenshots")
    args = parser.parse_args()

    # Load config
    with open(CONFIG_FILE) as f:
        screenshots = json.load(f)

    if args.list:
        for entry in screenshots:
            print(f"  {entry['name']:40s}  {entry['description']}")
        return 0

    # Filter if --only
    if args.only:
        screenshots = [s for s in screenshots if s["name"] == args.only]
        if not screenshots:
            print(f"Error: no screenshot named '{args.only}'")
            return 1

    # Ensure output directory exists
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Paths in the config are relative to the repository, and the user's own
    # settings and plugins stay out of the pictures
    os.chdir(PROJECT_ROOT)
    os.environ["XDG_CONFIG_HOME"] = tempfile.mkdtemp()
    os.environ["OZEN_INSTALLED_PLUGINS"] = "0"

    # Launch Qt app
    from PyQt6.QtWidgets import QApplication
    app = QApplication(sys.argv)

    from ozen.ui.main_window import MainWindow

    success = 0
    failures = 0

    for entry in screenshots:
        # Create a fresh window for each screenshot to avoid state leakage
        viewport = entry.get("viewport", {"width": 1280, "height": 800})
        win = MainWindow()
        win.resize(viewport["width"], viewport["height"])
        win.show()
        process_events(app, 300)

        try:
            if run_screenshot(win, app, entry):
                success += 1
            else:
                failures += 1
        except Exception as e:
            print(f"  Error capturing {entry['name']}: {e}")
            failures += 1
        finally:
            # Clean up dialog if any
            dialog = getattr(win, "_current_dialog", None)
            if dialog:
                dialog.close()
            # Mark as not dirty to avoid save-changes dialog
            win._is_dirty = False
            win.close()
            process_events(app, 100)

    print(f"\nDone: {success} captured, {failures} failed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
