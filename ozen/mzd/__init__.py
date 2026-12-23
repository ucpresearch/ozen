"""Annotation documents (``.mzd``, ``format: "<name>-doc/1"``): utterances holding
words holding phones, with who set each time.

``mzd_core.py``, ``EDITING.md``, ``LICENSE`` and ``vectors/`` are vendored
with the names changed, from the aligner's repository (MIT, ``src/aligner/mzd_core.py`` and ``docs/mzd/``;
ozen-web vendors the same files and the JavaScript twin of the core under
``src/lib/mzd/``).  ``edit.py`` turns the annotation editor's actions into
the core's edits; ``document.py`` keeps the open document.
"""
