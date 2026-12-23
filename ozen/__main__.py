"""
Entry point for Ozen.

This module provides the command-line interface for launching Ozen.
It handles argument parsing and initializes the Qt application.

Usage:
    python -m ozen [audio_file] [textgrid_file] [options]

Options:
    --tiers, -t     Comma-separated tier names to create
    --config, -c    Path to custom config file (YAML or JSON)

Examples:
    # Open the application
    python -m ozen

    # Open with an audio file
    python -m ozen recording.wav

    # Open with audio and existing TextGrid
    python -m ozen recording.wav annotations.TextGrid
    python -m ozen recording.wav recording.mzd      # an annotation document

    # Open with audio and create tiers
    python -m ozen recording.wav --tiers words,phones

    # Use a custom config file
    python -m ozen recording.wav --config myconfig.yaml
"""

import os
import sys
import faulthandler
import logging
import argparse
from pathlib import Path

from PyQt6.QtWidgets import QApplication
from PyQt6.QtCore import QTimer

from .ui.main_window import MainWindow
from . import config as config_module


def parse_args():
    """
    Parse command line arguments.

    Returns:
        argparse.Namespace with:
            - audio_file: Path to audio file (optional)
            - textgrid_file: Path to TextGrid file (optional)
            - tiers: List of tier names to create (optional)
            - config: Path to custom config file (optional)
            - debug: Print debug messages to stderr
    """
    parser = argparse.ArgumentParser(
        description="Ozen - Audio annotation tool"
    )
    parser.add_argument(
        "audio_file",
        nargs="?",
        help="Audio file to open (WAV, FLAC, OGG, MP3)"
    )
    parser.add_argument(
        "textgrid_file",
        nargs="?",
        help="TextGrid file to import (optional)"
    )
    parser.add_argument(
        "--tiers", "-t",
        help="Comma-separated tier names (e.g., -t words,phones)"
    )
    parser.add_argument(
        "--config", "-c",
        help="Path to custom config file (YAML or JSON)"
    )
    parser.add_argument(
        "--review", "-r",
        metavar="TABLE_OR_FOLDER",
        help="Review a results table (CSV/TSV, one token per row; see Review mode), "
             "or a folder holding the table (review.csv / review.tsv, or its only table) "
             "and the recordings"
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Print debug messages (e.g. audio playback details) to stderr"
    )
    return parser.parse_args()


def main() -> int:
    """
    Main entry point for the Ozen application.

    Creates the Qt application, shows the main window, and optionally
    loads files specified on the command line. File loading is deferred
    to after the event loop starts using QTimer to ensure the UI is
    fully initialized.

    Returns:
        Exit code from the Qt application (0 for success)
    """
    args = parse_args()

    # On a hard crash (segfault in Qt/PortAudio), dump every thread's
    # Python traceback to stderr so it can be diagnosed
    if sys.stderr is not None:
        faulthandler.enable(all_threads=True)

    logging.basicConfig(
        level=logging.DEBUG if args.debug else logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    if args.debug:
        # Keep third-party chatter out of Ozen's debug output
        for name in ("matplotlib", "PIL", "numba"):
            logging.getLogger(name).setLevel(logging.WARNING)

    # Load custom config if specified (must happen before MainWindow is created)
    if args.config:
        config_module.reload_config(args.config)

    # Initialize Qt application
    app = QApplication(sys.argv)
    app.setApplicationName("Ozen")
    app.setOrganizationName("Ozen")
    app.setDesktopFileName("ozen")

    window = MainWindow()

    # Parse comma-separated tier names from CLI
    tier_names = None
    if args.tiers:
        tier_names = [t.strip() for t in args.tiers.split(',') if t.strip()]

    # Set default tier names from CLI (takes priority over config)
    # This affects all future file opens, not just the initial one
    if tier_names:
        window.set_default_tier_names(tier_names)

    window.show()

    # Deferred file loading function - called after event loop starts
    def load_files():
        """Load audio and annotation files specified on command line."""
        if args.audio_file:
            # Load the audio file first (this also initializes the spectrogram)
            # _load_audio_file will use the default tiers set above (or from config)
            window._load_audio_file(args.audio_file)

            # Handle TextGrid file if provided - this overrides default tiers
            if args.textgrid_file:
                textgrid_path = Path(args.textgrid_file)
                if textgrid_path.suffix.lower() in ('.textgrid', '.txt', '.mzd', '.gz'):
                    # setup_textgrid_from_path handles both existing files
                    # and prompting to create new ones
                    window.setup_textgrid_from_path(args.textgrid_file, tier_names)

    if args.audio_file:
        # Defer file loading until after the Qt event loop starts
        # This ensures the window is fully initialized and visible
        QTimer.singleShot(100, load_files)
    if args.review:
        # After the audio, so a table without an audio column reviews it
        QTimer.singleShot(300, lambda: window.open_review_table(args.review))

    rc = app.exec()

    # Leave without interpreter teardown.  PyQt's exit cleanup walks
    # every wrapper it still tracks and intermittently segfaults on a
    # stale one (sip_api_get_address from cleanup_qobject), with or
    # without playback or the mirror.  Everything that must persist was
    # handled in MainWindow.closeEvent (saves, subprocess pool, temp
    # files), and QSettings writes happen as values are set.
    logging.shutdown()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(rc)


if __name__ == "__main__":
    sys.exit(main())
