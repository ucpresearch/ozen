# SPDX-License-Identifier: MIT
# Copyright (c) 2026 UCP Research
#
# Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
# documentation files (the "Software"), to deal in the Software without restriction, including without limitation the
# rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to
# permit persons to whom the Software is furnished to do so, subject to the following conditions: The above copyright
# notice and this permission notice shall be included in all copies or substantial portions of the Software.
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE
# WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
# COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
# OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
"""aligner-doc core (`format: "aligner-doc/1"`, docs/mzd/ + docs/aligner-doc.md): the readable document of a
recording's transcript and alignment: reader, writer, validator, TextGrid / tier views, and the edit API
(`apply_edit`, docs/mzd/EDITING.md).

SELF-CONTAINED: the Python standard library only, so another project can vendor this file byte for byte. Its twin
is web/lib/mzd/aligner-doc-core.mjs (JavaScript, no imports): the same input gives the same bytes, and the same edit
the same document (docs/mzd/vectors/, run by tests/test_mzd_core.py and web/test/mzd-core.mjs).

ONE file extension for every encoding (`EXT`): readable YAML by default, the JSON sibling and gzip as options. A
reader detects the encoding by CONTENT (gzip magic `1f 8b` -> decompress; then YAML, of which JSON is a subset).

The YAML trap: YAML 1.1 readers turn `n`, `y`, `no`, `on`, `off`, `true`, `null`, `~`, ... into booleans / None.
Those are phone symbols and words. So the writer double-quotes EVERY string, and the reader (`parse_yaml`, a small
YAML reader of our own, the twin of the JavaScript one) keeps every scalar a string, like PyYAML's BaseLoader, and
converts only the fields the schema says are numbers.
"""
from __future__ import annotations

import copy
import gzip as _gzip
import io
import math
import re
from pathlib import Path
from typing import Any, Optional, Union

FORMAT = "aligner-doc/1"
# A document may carry any `<name>-doc/1` tag; it is kept as it is when the document is written.
FORMAT_RE = re.compile(r"[A-Za-z0-9_-]+-doc/1")
# The one file extension of every encoding (YAML / JSON, plain / gzip).
EXT = ".mzd"
TIMES = ("given", "ratified", "aligned")
# When nothing says who set a time: a hand-written file's times are the caller's (given).
DEFAULT_TIMES = "given"

__all__ = ["FORMAT", "EXT", "TIMES", "DEFAULT_TIMES", "MARKS", "INTO", "GAP", "NS_KINDS", "SILENCE", "TOP_KEYS", "UTT_KEYS",
           "WORD_KEYS", "PHONE_KEYS", "NS_KEYS", "EDIT_KEYS", "FORM_KEYS", "AlignerDocError", "parse_yaml", "loads",
           "load_bytes", "read", "dumps", "dump_bytes", "write", "validate", "time_source", "adjacent_phone", "aligner_line",
           "plain_text", "to_textgrid", "to_tiers", "textgrid_from_view", "apply_edit", "fmt_time", "fmt_exact"]


class AlignerDocError(ValueError):
    """Every error of this module. `code`: "unreadable" (not YAML / JSON / a aligner-doc), "invalid" (breaks the
    schema; the message lists every problem found, up to 20), or an edit's error code (docs/mzd/EDITING.md:
    bad_path, bad_edit, bad_session, order, outside, overlap, children, deleted, not_deleted, untimed, speaker,
    splits_word, splits_phone, text_unsplittable, not_adjacent, inserted, not_coalesced)."""

    def __init__(self, message: str, code: Optional[str] = None):
        super().__init__(message)
        self.code = code


# ---------------------------------------------------------------------------
# The schema: each object's keys, in the order the writer puts them
# ---------------------------------------------------------------------------

TOP_KEYS = ("format", "recording", "audio", "duration", "language", "aligned_speaker", "times", "substates", "run",
            "edits", "utterances")
UTT_KEYS = ("speaker", "text", "start", "end", "times", "start_by", "end_by", "words", "nonspeech")
WORD_KEYS = ("word", "token", "pron", "pron_used", "form_from", "form_rules", "form_source", "other_forms",
             "start", "end", "times", "start_by", "end_by", "flags", "slots", "phones")
PHONE_KEYS = ("phone", "by", "deleted", "into", "start", "end", "times", "start_by", "end_by", "confidence", "substates")
NS_KEYS = ("kind", "phone", "start", "end", "times", "start_by", "end_by", "substates")
EDIT_KEYS = ("who", "tool", "at", "changes")
FORM_KEYS = ("phones", "from", "rules")

_TIME = {"duration", "start", "end"}
# who made a difference from a slot: a phone not placed (`deleted`), or one inserted / substituted (`by`): "rule" (the
# word's chosen form: a variant rule), "aligner" (the decoder), "person" (a human's correction)
MARKS = ("rule", "aligner", "person")
# a deleted slot realised by its adjacent placed phone (a coalescence, a merged geminate): `into: "next" | "prev"`
INTO = ("next", "prev")
# a slot the chosen pronunciation has nothing in (`slots: "f ih l _ m"`): reserved, never a phone symbol
GAP = "_"
# nonspeech kinds: a filler the decoder placed (its `phone`), a silence the aligner placed, a pause (the slicer's)
NS_KINDS = ("filler", "silence", "pause")
# the aligner's silence symbol: never in a document (a silence is a gap, or a `nonspeech` silence / pause)
SILENCE = "sil"
_STRLIST = {"pron", "form_rules", "flags", "rules"}
_INTS = {"pron_used", "changes"}
# lists written one element per line (YAML block sequences); everything else is written in flow style
_BLOCK = {"utterances", "words", "phones", "nonspeech", "edits"}
_BLOCK_MAPS = {"utterances", "words"}   # their elements are block mappings; the others: one line each
_WS = " \t\n\r\x0b\x0c"


def _keys_of(name: str) -> tuple:
    return {"utterances": UTT_KEYS, "words": WORD_KEYS, "phones": PHONE_KEYS, "nonspeech": NS_KEYS,
            "edits": EDIT_KEYS}[name]


def _is_int(x: Any) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


# ---------------------------------------------------------------------------
# Numbers: plain decimals, never exponents (the same arithmetic as the JavaScript twin)
# ---------------------------------------------------------------------------

_POW = (1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0, 1000000.0)


def fmt_fixed(x: float, d: int) -> str:
    """`x` rounded to `d` decimals (floor(x * 10^d + 0.5)), written as a plain decimal with trailing zeros (and a
    bare point) removed: 32.27, 0.00001, -3, 0."""
    x = float(x)
    if not math.isfinite(x):
        raise AlignerDocError(f"fmt_fixed: {x} is not finite", "invalid")
    p = _POW[d]
    n = math.floor(x * p + 0.5)
    neg = n < 0
    n = -n if neg else n
    ip = n // int(p)
    fp = n - ip * int(p)
    s = str(ip)
    if d:
        f = str(fp).rjust(d, "0").rstrip("0")
        if f:
            s += "." + f
    if neg and s != "0":
        s = "-" + s
    return s


def fmt_time(x: float) -> str:
    """A time in seconds, to the microsecond (`fmt_fixed(x, 6)`)."""
    return fmt_fixed(x, 6)


_NUM_STR = re.compile(r"^(-?)(\d+)(?:\.(\d+))?(?:[eE]([+-]?\d+))?$")


def fmt_exact(x: Any) -> str:
    """The shortest decimal that reads back as the same double (Python's repr and JS's String agree on the
    digits), laid out without an exponent. Integers as integers."""
    if isinstance(x, bool):
        raise AlignerDocError("fmt_exact: a bool", "invalid")
    if isinstance(x, int):
        return str(x)
    x = float(x)
    if not math.isfinite(x):
        raise AlignerDocError(f"fmt_exact: {x} is not finite", "invalid")
    m = _NUM_STR.match(repr(x))
    sign, ip, fp, ex = m.group(1), m.group(2), m.group(3) or "", m.group(4)
    digits = ip + fp
    point = len(ip) + (int(ex) if ex else 0)
    if point <= 0:
        out_i, out_f = "0", "0" * (-point) + digits
    elif point >= len(digits):
        out_i, out_f = digits + "0" * (point - len(digits)), ""
    else:
        out_i, out_f = digits[:point], digits[point:]
    out_i = out_i.lstrip("0") or "0"
    out_f = out_f.rstrip("0")
    out = out_i + ("." + out_f if out_f else "")
    return "-" + out if sign and out != "0" else out


# ---------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------

_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _qs(s: str) -> str:
    """A double-quoted string, valid in YAML and JSON: `"` `\\` and every control / YAML line-break
    character escaped as \\uXXXX (U+007F, U+0085, U+2028, U+2029, U+FEFF too: YAML folds or drops them)."""
    out = ['"']
    for ch in s:
        c = ord(ch)
        if ch == '"':
            out.append('\\"')
        elif ch == "\\":
            out.append("\\\\")
        elif c < 0x20 or c in (0x7F, 0x85, 0x2028, 0x2029, 0xFEFF):
            out.append("\\u%04x" % c)
        else:
            out.append(ch)
    out.append('"')
    return "".join(out)


def _key(k: str, js: bool) -> str:
    return _qs(k) if js or not _IDENT.match(k) else k


def _scalar(key: str, v: Any, js: bool) -> str:
    """One value, by the schema's type for its key."""
    if key == "substates" and not isinstance(v, str):
        return "[" + (",".join if js else ", ".join)("null" if x is None else fmt_time(x) for x in v) + "]"
    if key == "run":
        sep = "," if js else ", "
        order = (["from"] if "from" in v else []) + sorted(k for k in v if k != "from")
        return "{" + sep.join(_key(k, js) + (":" if js else ": ") + _qs(str(v[k])) for k in order) + "}"
    if key == "other_forms":
        return "[" + ("," if js else ", ").join(_flow(f, FORM_KEYS, js) for f in v) + "]"
    if key in _STRLIST:
        return "[" + ("," if js else ", ").join(_qs(str(x)) for x in v) + "]"
    if key in _TIME:
        return fmt_time(v)
    if key == "confidence":
        return fmt_exact(float(v))
    if key in _INTS and _is_int(v):
        return str(v)
    if isinstance(v, str):
        return _qs(v)
    raise AlignerDocError(f"aligner-doc: cannot write {key} = {v!r}", "invalid")


def _flow(d: dict, keys: tuple, js: bool) -> str:
    sep, col = ("," , ":") if js else (", ", ": ")
    return "{" + sep.join(_key(k, js) + col + _scalar(k, d[k], js) for k in keys if k in d) + "}"


def _yaml_map(d: dict, keys: tuple, indent: int, first_prefix: str, L: list) -> None:
    """A block mapping: the first key after `first_prefix` (a `- ` item), the rest at `indent`."""
    first = True
    pad = " " * indent
    for k in keys:
        if k not in d:
            continue
        lead = first_prefix if first else pad
        first = False
        v = d[k]
        if k in _BLOCK:
            if not v:
                L.append(f"{lead}{k}: []")
                continue
            L.append(f"{lead}{k}:")
            sub = indent + 2
            for item in v:
                if k in _BLOCK_MAPS:
                    _yaml_map(item, _keys_of(k), sub + 2, " " * sub + "- ", L)
                else:
                    L.append(" " * sub + "- " + _flow(item, _keys_of(k), False))
        else:
            L.append(f"{lead}{k}: {_scalar(k, v, False)}")
    if first:   # an empty mapping
        L.append(first_prefix + "{}")


def _json_block(k: str, v: list) -> str:
    if not v:
        return _qs(k) + ":[]"
    if k in _BLOCK_MAPS:
        return _qs(k) + ":[\n" + ",\n".join(_json_obj(x, _keys_of(k)) for x in v) + "\n]"
    return _qs(k) + ":[\n" + ",\n".join(_flow(x, _keys_of(k), True) for x in v) + "\n]"


def _json_obj(d: dict, keys: tuple) -> str:
    return "{" + ",".join(_json_block(k, d[k]) if k in _BLOCK else _qs(k) + ":" + _scalar(k, d[k], True)
                          for k in keys if k in d) + "}"


def dumps(doc: dict, encoding: str = "yaml") -> str:
    """The document's text: `encoding` "yaml" (readable, the default) or "json". Deterministic:
    keys in the schema's order, times by `fmt_time` (microseconds, no trailing zeros), every
    string double-quoted. The document is validated first."""
    validate(doc)
    if encoding == "yaml":
        L: list = []
        _yaml_map(doc, TOP_KEYS, 0, "", L)
        return "\n".join(L) + "\n"
    if encoding == "json":
        parts = [_json_block(k, doc[k]) if k in _BLOCK else _qs(k) + ":" + _scalar(k, doc[k], True)
                 for k in TOP_KEYS if k in doc]
        return "{\n" + ",\n".join(parts) + "\n}\n"
    raise AlignerDocError(f"aligner-doc: encoding {encoding!r} (yaml or json)", "invalid")


def dump_bytes(doc: dict, encoding: str = "yaml", gzip: bool = False) -> bytes:
    """The file's bytes (gzip: mtime 0, level 9)."""
    data = dumps(doc, encoding).encode("utf-8")
    if not gzip:
        return data
    buf = io.BytesIO()
    with _gzip.GzipFile(fileobj=buf, mode="wb", mtime=0, compresslevel=9) as g:
        g.write(data)
    return buf.getvalue()


def write(doc: dict, path: Union[str, Path], encoding: str = "yaml", gzip: bool = False) -> None:
    Path(path).write_bytes(dump_bytes(doc, encoding, gzip))


# ---------------------------------------------------------------------------
# A small YAML reader: every scalar a string (PyYAML's BaseLoader), block + flow collections, comments.
# The twin of the JavaScript parseYaml, step for step.
# ---------------------------------------------------------------------------

_SIMPLE = {"0": "\0", "a": "\x07", "b": "\b", "t": "\t", "\t": "\t", "n": "\n", "v": "\x0b", "f": "\f", "r": "\r",
           "e": "\x1b", " ": " ", '"': '"', "/": "/", "\\": "\\", "N": "\x85", "_": "\xa0", "L": " ",
           "P": " "}
_HEX = re.compile(r"^[0-9a-fA-F]+$")
_FLOW_IND = ",[]{}"


class _Yaml:
    def __init__(self, text: str):
        self.t = text.replace("\r\n", "\n").replace("\r", "\n")
        self.n = len(self.t)
        self.i = 0

    def c(self, p: int) -> str:
        return self.t[p] if 0 <= p < self.n else ""

    def err(self, m: str):
        raise AlignerDocError(f"not readable as YAML / JSON: line {self.t[:self.i].count(chr(10)) + 1}: {m}",
                             "unreadable")

    def col(self) -> int:
        return self.i - (self.t.rfind("\n", 0, self.i) + 1)

    def eol_at(self, p: int) -> bool:
        return p >= self.n or self.t[p] == "\n"

    def skip_ws(self):
        t, n = self.t, self.n
        while True:
            while self.i < n and t[self.i] in " \t\n":
                self.i += 1
            if self.i < n and t[self.i] == "#":
                while self.i < n and t[self.i] != "\n":
                    self.i += 1
                continue
            i = self.i
            if (i < n and self.col() == 0 and (t.startswith("---", i) or t.startswith("...", i))
                    and (i + 3 >= n or t[i + 3] in " \t\n")):
                self.i += 3
                continue
            return

    def skip_spaces(self):
        while self.i < self.n and self.t[self.i] in " \t":
            self.i += 1

    def rest_of_line(self):   # only spaces / a comment may follow a value
        self.skip_spaces()
        if self.i < self.n and self.t[self.i] == "#":
            while self.i < self.n and self.t[self.i] != "\n":
                self.i += 1
        if not self.eol_at(self.i):
            self.err(f"unexpected {self.t[self.i]!r}")

    def quoted(self) -> str:
        t, n = self.t, self.n
        q = t[self.i]
        self.i += 1
        out = []
        while True:
            if self.i >= n:
                self.err("unterminated string")
            ch = t[self.i]
            if q == "'" and ch == "'":
                if self.c(self.i + 1) == "'":
                    out.append("'")
                    self.i += 2
                    continue
                self.i += 1
                return "".join(out)
            if q == '"' and ch == '"':
                self.i += 1
                return "".join(out)
            if ch == "\n":   # line folding: one line break -> a space, each blank line -> "\n"
                s = "".join(out).rstrip(" \t")
                out = [s]
                breaks = 0
                while self.i < n and t[self.i] in "\n \t":
                    if t[self.i] == "\n":
                        breaks += 1
                    self.i += 1
                out.append("\n" * (breaks - 1) if breaks > 1 else " ")
                continue
            if q == '"' and ch == "\\":
                e = self.c(self.i + 1)
                if e != "" and e in _SIMPLE:
                    out.append(_SIMPLE[e])
                    self.i += 2
                    continue
                ln = {"x": 2, "u": 4, "U": 8}.get(e)
                if ln:
                    h = t[self.i + 2:self.i + 2 + ln]
                    if not _HEX.match(h) or len(h) != ln:
                        self.err(f"bad escape \\{e}{h}")
                    out.append(chr(int(h, 16)))
                    self.i += 2 + ln
                    continue
                if e == "\n":
                    self.i += 2
                    while self.i < n and t[self.i] in " \t":
                        self.i += 1
                    continue
                self.err(f"bad escape \\{e}")
            out.append(ch)
            self.i += 1

    def plain(self, in_flow: bool) -> str:
        """A plain scalar, up to the end of the line (block) or a flow indicator (flow); a " #" starts a comment."""
        t, n = self.t, self.n
        s = self.i
        while self.i < n and t[self.i] != "\n":
            ch = t[self.i]
            if ch == "#" and self.i > s and t[self.i - 1] in " \t":
                break
            if ch == ":":
                nx = self.c(self.i + 1)
                if self.i + 1 >= n or nx in " \t\n" or (in_flow and nx in _FLOW_IND):
                    break
            if in_flow and ch in _FLOW_IND:
                break
            self.i += 1
        return t[s:self.i].rstrip(" \t")

    def skip_flow_ws(self):
        t, n = self.t, self.n
        while True:
            while self.i < n and t[self.i] in " \t\n":
                self.i += 1
            if self.i < n and t[self.i] == "#":
                while self.i < n and t[self.i] != "\n":
                    self.i += 1
                continue
            return

    def flow_value(self):
        ch = self.c(self.i)
        if ch in ("{", "["):
            return self.flow_coll()
        if ch in ('"', "'"):
            return self.quoted()
        return self.plain(True)

    def flow_coll(self):
        opening = self.t[self.i]
        self.i += 1
        if opening == "[":
            a = []
            while True:
                self.skip_flow_ws()
                if self.c(self.i) == "]":
                    self.i += 1
                    return a
                a.append(self.flow_value())
                self.skip_flow_ws()
                if self.c(self.i) == ",":
                    self.i += 1
                    continue
                if self.c(self.i) == "]":
                    self.i += 1
                    return a
                self.err("expected , or ]")
        o: dict = {}
        while True:
            self.skip_flow_ws()
            if self.c(self.i) == "}":
                self.i += 1
                return o
            k = self.quoted() if self.c(self.i) in ('"', "'") else self.plain(True)
            self.skip_flow_ws()
            if self.c(self.i) != ":":
                self.err("expected :")
            self.i += 1
            self.skip_flow_ws()
            o[k] = "" if self.c(self.i) in (",", "}") else self.flow_value()
            self.skip_flow_ws()
            if self.c(self.i) == ",":
                self.i += 1
                continue
            if self.c(self.i) == "}":
                self.i += 1
                return o
            self.err("expected , or }")

    def key_at(self):
        """A block mapping key at i: (key, end just past the ':') or None."""
        s = self.i
        if self.c(self.i) in ('"', "'"):
            k = self.quoted()
            self.skip_spaces()
        else:
            k = self.plain(False)
        ok = self.i < self.n and self.t[self.i] == ":" and (self.i + 1 >= self.n or self.t[self.i + 1] in " \t\n")
        end = self.i + 1
        self.i = s
        return (k, end) if ok else None

    def is_dash(self) -> bool:
        return self.c(self.i) == "-" and (self.i + 1 >= self.n or self.t[self.i + 1] in " \t\n")

    def node(self):
        if self.i >= self.n:
            return ""
        if self.is_dash():
            return self.seq(self.col())
        if self.t[self.i] in ("{", "["):
            v = self.flow_coll()
            self.rest_of_line()
            return v
        if self.key_at():
            return self.map(self.col())
        if self.t[self.i] in ("|", ">"):
            self.err("block scalars (| and >) are not read; write the string in double quotes")
        v = self.quoted() if self.t[self.i] in ('"', "'") else self.plain(False)
        self.rest_of_line()
        return v

    def after_indicator(self, c: int, allow_same_col_dash: bool):   # a value on the following lines (or none)
        self.rest_of_line()
        self.skip_ws()
        if self.i < self.n and (self.col() > c or (allow_same_col_dash and self.col() == c and self.is_dash())):
            return self.node()
        return ""

    def map(self, c: int) -> dict:
        o: dict = {}
        while True:
            self.skip_ws()
            if self.i >= self.n or self.col() < c:
                return o
            if self.col() > c:
                self.err("bad indentation")
            k = self.key_at()
            if not k:
                return o
            self.i = k[1]
            self.skip_spaces()
            if self.eol_at(self.i) or self.t[self.i] == "#":
                o[k[0]] = self.after_indicator(c, True)
            else:
                o[k[0]] = self.node()

    def seq(self, c: int) -> list:
        a = []
        while True:
            self.skip_ws()
            if self.i >= self.n or self.col() != c or not self.is_dash():
                if self.i < self.n and self.col() > c:
                    self.err("bad indentation")
                return a
            self.i += 1
            self.skip_spaces()
            if self.eol_at(self.i) or self.t[self.i] == "#":
                a.append(self.after_indicator(c, False))
            else:
                a.append(self.node())

    def document(self):
        if self.t[:1] == "﻿":
            self.i = 1
        self.skip_ws()
        v = self.node()
        self.skip_ws()
        if self.i < self.n:
            self.err("unexpected content after the document")
        return v


def parse_yaml(text: str) -> Any:
    """The YAML (or JSON) text as nested dicts / lists of STRINGS (every scalar a string; an empty value ""):
    block mappings and sequences, flow collections (across lines: JSON), double- and single-quoted strings,
    comments; not anchors, tags or block scalars."""
    return _Yaml(text).document()


# ---------------------------------------------------------------------------
# Reading: every scalar a string, then the schema's types
# ---------------------------------------------------------------------------

_NUMBER = re.compile(r"^[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?$")


def _is_format(x) -> bool:
    return isinstance(x, str) and FORMAT_RE.fullmatch(x) is not None


def _bad(m: str) -> AlignerDocError:
    return AlignerDocError(m, "unreadable")


def _num(s: Any, where: str) -> float:
    if not isinstance(s, str) or not _NUMBER.match(s):
        raise _bad(f"{where}: {s!r} is not a number")
    x = float(s)
    if not math.isfinite(x):
        raise _bad(f"{where}: {s!r} is not finite")
    return x


def _strv(s: Any, where: str) -> str:
    if not isinstance(s, str):
        raise _bad(f"{where}: expected a string, got {type(s).__name__}")
    return s


def _strlist(v: Any, where: str) -> list:
    if not isinstance(v, list):
        raise _bad(f"{where}: expected a list of strings")
    return [_strv(x, f"{where}[{i}]") for i, x in enumerate(v)]


def _typed(node: Any, keys: tuple, where: str) -> dict:
    if not isinstance(node, dict):
        raise _bad(f"{where or 'the document'}: expected a mapping, got {type(node).__name__}")
    out: dict = {}
    for k, v in node.items():
        w = f"{where}.{k}" if where else str(k)
        if k not in keys:
            raise _bad(f"{w}: unknown key (known here: {', '.join(keys)})")
        if k == "phones" and keys is FORM_KEYS:
            out[k] = _strv(v, w)
        elif k in _BLOCK:
            if v == "":
                v = []
            if not isinstance(v, list):
                raise _bad(f"{w}: expected a list")
            out[k] = [_typed(x, _keys_of(k), f"{w}[{i}]") for i, x in enumerate(v)]
        elif k in _TIME or k == "confidence":
            out[k] = _num(v, w)
        elif k in _INTS:
            if not isinstance(v, str) or not re.match(r"^\d+$", v):
                raise _bad(f"{w}: {v!r} is not an integer (0, 1, ...)")
            out[k] = int(v)
        elif k in _STRLIST:
            out[k] = _strlist(v, w)
        elif k == "substates":
            if where == "" or "." not in w:   # top level: "kept" / "starts"
                out[k] = _strv(v, w)
            else:
                if not isinstance(v, list):
                    raise _bad(f"{w}: expected a list")
                out[k] = [None if x in ("null", "~", "") else
                          (int(x) if isinstance(x, str) and re.match(r"^-?\d+$", x) else _num(x, f"{w}[{i}]"))
                          for i, x in enumerate(v)]
        elif k == "run":
            if not isinstance(v, dict):
                raise _bad(f"{w}: expected a mapping")
            out[k] = {str(a): _strv(b, f"{w}.{a}") for a, b in v.items()}
        elif k == "other_forms":
            if not isinstance(v, list):
                raise _bad(f"{w}: expected a list")
            out[k] = [_typed(x, FORM_KEYS, f"{w}[{i}]") for i, x in enumerate(v)]
        else:
            out[k] = _strv(v, w)
    return out


def loads(data: Union[str, bytes]) -> dict:
    """A document from its bytes or text, any encoding (gzip detected by its magic bytes;
    JSON read as the YAML it is). Validated."""
    if isinstance(data, (bytes, bytearray)):
        if data[:2] == b"\x1f\x8b":
            data = _gzip.decompress(bytes(data))
        data = bytes(data).decode("utf-8")
    tree = parse_yaml(data)
    if not isinstance(tree, dict) or not _is_format(tree.get("format")):
        got = tree.get("format") if isinstance(tree, dict) else type(tree).__name__
        raise _bad(f"not a <name>-doc/1 document (format: {got!r})")
    doc = _typed(tree, TOP_KEYS, "")
    validate(doc)
    return doc


def load_bytes(data: bytes) -> dict:
    """A document from a file's bytes (gzip detected by its magic bytes). The same as `loads`."""
    return loads(data)


def read(path: Union[str, Path]) -> dict:
    return loads(Path(path).read_bytes())


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def _t(x: float) -> str:
    return fmt_time(x)


def validate(doc: dict) -> None:
    """Raise AlignerDocError (code "invalid") listing what breaks the schema: required keys, known values,
    start <= end, every child's times inside its nearest timed ancestor's, timed siblings in time order
    (utterances per speaker), deleted phones untimed, a word's phones = its slots, no `sil`, the `edits` log,
    and, with `aligned_speaker`, words / nonspeech only under that speaker's utterances."""
    errs: list = []

    def err(where, msg):
        if len(errs) < 20:
            errs.append(f"{where}: {msg}")

    if not _is_format(doc.get("format")):
        err("format", f"must be '<name>-doc/1', e.g. {FORMAT!r}")
    if "utterances" not in doc:
        err("utterances", "required (may be empty)")
    for k in doc:
        if k not in TOP_KEYS:
            err(k, "unknown key")
    if "times" in doc and doc["times"] not in TIMES:
        err("times", f"{doc['times']!r} is not one of {', '.join(TIMES)}")
    if "substates" in doc and doc["substates"] not in ("kept", "starts"):
        err("substates", f"{doc['substates']!r} is not kept or starts")
    if (doc.get("run") or {}).get("edge_silence", "true") not in ("true", "false"):
        err("run.edge_silence", f"{doc['run']['edge_silence']!r} is not true or false")
    if "edits" in doc:
        if not isinstance(doc["edits"], list):
            err("edits", "expected a list")
        else:
            for j, e in enumerate(doc["edits"]):
                ew = f"edits[{j}]"
                if not isinstance(e, dict):
                    err(ew, "expected a mapping")
                    continue
                for k in e:
                    if k not in EDIT_KEYS:
                        err(ew, f"unknown key {k!r}")
                for k in ("who", "tool", "at"):
                    if not isinstance(e.get(k), str):
                        err(ew, f"{k} is required (a string)")
                if not (_is_int(e.get("changes")) and e["changes"] >= 1):
                    err(ew, "changes is required (an integer >= 1)")
    aligned = doc.get("aligned_speaker")

    def own(o, keys, where, span):
        """Checks on one object; returns its (start, end) bound for its children."""
        for k in o:
            if k not in keys:
                err(where, f"unknown key {k!r}")
        for k in ("times", "start_by", "end_by"):
            if k in o and o[k] not in TIMES:
                err(f"{where}.{k}", f"{o[k]!r} is not one of {', '.join(TIMES)}")
        for k, e in (("start_by", "start"), ("end_by", "end")):
            if k in o and e not in o:
                err(f"{where}.{k}", f"set but the object has no {e}")
        a, b = o.get("start"), o.get("end")
        for k in ("start", "end"):
            if k in o and o[k] < 0:
                err(f"{where}.{k}", "negative")
        if a is not None and b is not None and a > b:
            err(where, f"start {_t(a)} is after end {_t(b)}")
        lo, hi = span
        for k in ("start", "end"):
            x = o.get(k)
            if x is None:
                continue
            if lo is not None and x < lo:
                err(where, f"{k} {_t(x)} is before its parent's start {_t(lo)}")
            if hi is not None and x > hi:
                err(where, f"{k} {_t(x)} is after its parent's end {_t(hi)}")
        return (a if a is not None else lo, b if b is not None else hi)

    def ordered(items, where_of):
        last = None
        for j, o in enumerate(items):
            for k in ("start", "end"):
                x = o.get(k)
                if x is None:
                    continue
                if last is not None and x < last[0]:
                    err(where_of(j), f"{k} {_t(x)} is before the previous sibling's time {_t(last[0])}")
                last = (x,)

    utts = doc.get("utterances") or []
    by_speaker: dict = {}
    for ui, u in enumerate(utts):
        uw = f"utterances[{ui}]"
        by_speaker.setdefault(u.get("speaker"), []).append((ui, u))
        span = own(u, UTT_KEYS, uw, (None, doc.get("duration")))
        words = u.get("words") or []
        if aligned is not None and u.get("speaker") != aligned and (words or u.get("nonspeech")):
            err(uw, f"words / nonspeech under speaker {u.get('speaker')!r}: only the aligned speaker's "
                    f"({aligned!r}) utterances have them")
        ordered(words, lambda j: f"{uw}.words[{j}]")
        ordered(u.get("nonspeech") or [], lambda j: f"{uw}.nonspeech[{j}]")
        for ni, n in enumerate(u.get("nonspeech") or []):
            nw = f"{uw}.nonspeech[{ni}]"
            own(n, NS_KEYS, nw, span)
            if "kind" not in n:
                err(nw, "kind is required")
            elif n["kind"] not in NS_KINDS:
                err(nw, f"kind {n['kind']!r} is not one of {', '.join(NS_KINDS)}")
            elif n["kind"] == "filler" and "phone" not in n:
                err(nw, "a filler needs its phone")
            elif n["kind"] != "filler" and "phone" in n:
                err(nw, f"a {n['kind']} has no phone (it is a gap, not a phone)")
            if n.get("phone") == SILENCE:
                err(nw, f"{SILENCE!r} is not a phone (a silence is a gap, or a nonspeech silence)")
        for wi, w in enumerate(words):
            ww = f"{uw}.words[{wi}]"
            wspan = own(w, WORD_KEYS, ww, span)
            if not any(k in w for k in ("word", "pron", "token")):
                err(ww, "needs word, pron or token")
            for k in ("form_from", "form_rules"):
                if k in w and not w.get("phones"):
                    err(ww, f"{k} without phones")
            pron = w.get("pron") or []
            if any(SILENCE in f.split() for f in pron):
                err(ww, f"{SILENCE!r} in pron (a silence is a gap, or a nonspeech silence)")
            if any(GAP in f.split() for f in pron):
                err(ww, f"{GAP!r} in pron (it marks an empty slot in `slots`, never a phone)")
            phones = w.get("phones") or []
            used = w.get("pron_used")
            if used is not None and not (_is_int(used) and 0 <= used < len(pron)):
                err(f"{ww}.pron_used", f"{used!r} is not an index into its pron ({len(pron)} forms)")
                used = None
            base = pron[used or 0].split() if pron else None
            if "slots" in w:
                sl = w["slots"].split() if isinstance(w["slots"], str) else []
                if base is None or not phones:
                    err(ww, "slots without pron and phones")
                elif GAP not in sl:
                    err(f"{ww}.slots", f"no {GAP!r}: a word without an insertion leaves slots out")
                elif [x for x in sl if x != GAP] != base:
                    err(f"{ww}.slots", f"{w['slots']!r} without its {GAP!r} is not its chosen pronunciation "
                                       f"{' '.join(base)!r}")
            slots = slots_of(w)
            if slots is not None and phones and len(phones) != len(slots):
                err(ww, f"{len(phones)} phones for {len(slots)} slots ({' '.join(slots)!r}): one phone per slot")
                slots = None
            ordered(phones, lambda j: f"{ww}.phones[{j}]")
            for pi, p in enumerate(phones):
                pw = f"{ww}.phones[{pi}]"
                own(p, PHONE_KEYS, pw, wspan)
                if "phone" not in p:
                    err(pw, "phone is required")
                if p.get("phone") == SILENCE:
                    err(pw, f"{SILENCE!r} is not a phone (a silence is a gap, or a nonspeech silence)")
                if p.get("phone") == GAP:
                    err(pw, f"{GAP!r} is not a phone (it marks an empty slot in `slots`)")
                for k in ("deleted", "by"):
                    if k in p and p[k] not in MARKS:
                        err(f"{pw}.{k}", f"{p[k]!r} is not one of {', '.join(MARKS)}")
                if "deleted" in p and ("start" in p or "end" in p):
                    err(pw, "a deleted phone has no times")
                if "into" in p:
                    a = adjacent_phone(u, wi, pi, p["into"]) if p["into"] in INTO else None
                    if p["into"] not in INTO:
                        err(f"{pw}.into", f"{p['into']!r} is not one of {', '.join(INTO)}")
                    elif "deleted" not in p:
                        err(pw, "into on a phone that is not deleted (only a deleted slot is realised by its "
                                "neighbour)")
                    elif a is None:
                        err(pw, f"into {p['into']!r}: no adjacent phone in the utterance")
                    elif "deleted" in words[a[0]]["phones"][a[1]]:
                        err(pw, f"into {p['into']!r}: the adjacent phone is deleted (it must be placed)")
                if slots is None or "phone" not in p:
                    continue
                s = slots[pi]
                if s == GAP:
                    if "by" not in p:
                        err(pw, f"an inserted phone (slot {GAP!r}) says who inserted it: by")
                    if "deleted" in p:
                        err(pw, "an inserted phone is not deleted")
                elif p["phone"] != s and "by" not in p:
                    err(pw, f"{p['phone']!r} is not its slot {s!r} (a substitution says who made it: by)")
                elif p["phone"] == s and "by" in p:
                    err(pw, f"by on a phone that is its slot {s!r} (nothing was inserted or substituted)")
    for sp, items in by_speaker.items():
        ordered([u for _, u in items], lambda j, items=items: f"utterances[{items[j][0]}]")
    if errs:
        raise AlignerDocError("not a valid aligner-doc:\n  " + "\n  ".join(errs), "invalid")


def adjacent_phone(u: dict, wi: int, pi: int, direction: str) -> Optional[tuple]:
    """The phone right next to phone `pi` of word `wi` in utterance `u`, in document order ("next": the next phone of
    the word, else the first phone of the next word; "prev": the previous one, else the previous word's last):
    (wi, pi), or None (the utterance's edge, or a neighbouring word without phones)."""
    words = u.get("words") or []
    ph = words[wi].get("phones") or []
    if direction == "next":
        if pi + 1 < len(ph):
            return (wi, pi + 1)
        return (wi + 1, 0) if wi + 1 < len(words) and words[wi + 1].get("phones") else None
    if pi > 0:
        return (wi, pi - 1)
    return (wi - 1, len(words[wi - 1]["phones"]) - 1) if wi > 0 and words[wi - 1].get("phones") else None


def time_source(doc: dict, obj: dict, edge: str) -> str:
    """Who set `obj`'s `edge` ("start" / "end"): its `<edge>_by`, else its `times`, else the
    document's `times`, else "given". Given times outrank computed ones."""
    return obj.get(f"{edge}_by") or obj.get("times") or doc.get("times") or DEFAULT_TIMES


# ---------------------------------------------------------------------------
# A word's tokens, slots and chosen form; the aligner's line and the plain text of an utterance
# ---------------------------------------------------------------------------

def parse_token(label: str) -> tuple:
    """A words-tier label -> (forms, word): `forms||word`, '|' alternatives, phones joined by '-' or by spaces."""
    t = label.strip(" \t\n\r")
    word = None
    i = t.find("||")
    spec = t
    if i >= 0:
        spec, word = t[:i], t[i + 2:]
    if "|" in spec:
        forms = [f.split("-") for f in spec.split("|")]
    elif " " in spec:
        forms = [[x for x in spec.split(" ") if x != ""]]
    else:
        forms = [spec.split("-")]
    return forms, word


def offered(token: str) -> tuple:
    """A words-tier label -> (pron, word): the token's forms, `sil` stripped at the edges, repeats dropped, and the
    word after `||` (None without)."""
    forms, word = parse_token(token)
    pron: list = []
    for f in forms:
        a, b = 0, len(f)
        while a < b and f[a] == SILENCE:
            a += 1
        while b > a and f[b - 1] == SILENCE:
            b -= 1
        s = " ".join(f[a:b])
        if s not in pron:
            pron.append(s)
    return pron, word


def token_of(pron: list, word: Optional[str]) -> str:
    """The token a word's pron + word spell (`p-r-o|p-r-o2||word`)."""
    s = "|".join("-".join(f.split()) for f in pron)
    return s + ("||" + word if word is not None else "") if s else (word or "")


def slots_of(w: dict) -> Optional[list]:
    """The word's slots: `slots` split, else its chosen pronunciation (`pron[pron_used]`, `pron[0]` by default)
    split; a word without pron: None."""
    pron = w.get("pron") or []
    if not pron:
        return None
    if isinstance(w.get("slots"), str):
        return w["slots"].split()
    used = w.get("pron_used") or 0
    return pron[used].split() if _is_int(used) and 0 <= used < len(pron) else None


def chosen_of(w: dict) -> Optional[str]:
    """The word's chosen form (phones joined by spaces), read off its slots and phones: each slot's symbol,
    except a slot `deleted: "rule"` (the form leaves it out) and a slot whose phone a rule substituted (`by:
    "rule"`: that phone), plus the phones a rule inserted (slot `_`, `by: "rule"`). An "aligner" / "person"
    mark corrects the alignment, not the form. No phones: the chosen pronunciation; no pron: the phones."""
    pron = w.get("pron") or []
    phones = w.get("phones")
    slots = slots_of(w)
    if not phones:
        return pron[w.get("pron_used") or 0] if pron else None
    if slots is None:
        slots = [p["phone"] for p in phones]
    out = []
    for s, p in zip(slots, phones):
        if s == GAP:
            if p.get("by") == "rule":
                out.append(p["phone"])
        elif p.get("deleted") != "rule":
            out.append(p["phone"] if p.get("by") == "rule" else s)
    return " ".join(out)


def word_text(w: dict) -> str:
    """The word as plain text: `word`, else its first form's phones joined by `-`, else its token."""
    if "word" in w:
        return w["word"]
    pron = w.get("pron") or []
    return "-".join(pron[0].split()) if pron else w.get("token", "")


def _line_token(w: dict) -> str:
    """The word as the aligner's line spells it: `p-r-o|p-r-o2||word` from pron + word."""
    pron = w.get("pron") or []
    if pron:
        return token_of(pron, w.get("word"))
    return w["word"] if "word" in w else w.get("token", "")


def aligner_line(doc: dict, u: dict) -> str:
    """The utterance as the aligner's input line: its words' tokens (`s-ow||so`), between `sil` at both edges
    when the run offered an optional silence at each utterance edge (`run.edge_silence` "true"). Rebuilt from
    the words; the document itself never holds it. A document without a run: no edge `sil`."""
    toks = [_line_token(w) for w in u.get("words") or []]
    if (doc.get("run") or {}).get("edge_silence") == "true":
        toks = [SILENCE] + toks + [SILENCE]
    return " ".join(toks)


def plain_text(u: dict) -> str:
    """The utterance's plain text: `text`, else its words' plain text joined by spaces."""
    if "text" in u:
        return u["text"]
    return " ".join(word_text(w) for w in u.get("words") or [])


def default_source(pron: list, chosen: str, form_from: Optional[str]) -> str:
    """The decoder's default form source of a chosen form."""
    if pron and chosen == pron[0]:
        return "canonical"
    if chosen in pron:
        return "stated"
    return form_from or "decode"


def word_label(w: dict) -> str:
    """The word's label on a words tier: the chosen form's phones joined by '-' (a word whose token is
    space-separated, `ow k ey`, and which kept that form: as spelled) + `||word`; without pron or phones: its
    word (else token)."""
    pron = w.get("pron") or []
    chosen = chosen_of(w)
    if chosen is None:
        return w.get("word", w.get("token", ""))
    spec = w.get("token", "").split("||")[0]
    sep = " " if (" " in spec.strip(_WS) and "|" not in spec and pron and chosen == pron[0]) else "-"
    return sep.join(chosen.split()) + ("||" + w["word"] if "word" in w else "")


# ---------------------------------------------------------------------------
# Tiers: TextGrid and the editor's view
# ---------------------------------------------------------------------------

def timed(o: dict) -> bool:
    return o.get("start") is not None and o.get("end") is not None


def speakers_of(doc: dict) -> list:
    out: list = []
    for u in doc["utterances"]:
        if u.get("speaker") not in out:
            out.append(u.get("speaker"))
    return out


def _by_time(x):
    return (x[0], x[1])


def utt_tiers(doc: dict, label) -> list:
    """One utterance tier per speaker (in order of their first utterance; `utterances` for none):
    [(name, [[a, b, label(u), {"u": ui}]])], in time order."""
    utts = doc["utterances"]
    return [(sp if sp is not None else "utterances",
             sorted([[u["start"], u["end"], label(u), {"u": ui}] for ui, u in enumerate(utts)
                     if u.get("speaker") == sp and timed(u)], key=_by_time))
            for sp in speakers_of(doc)] or [("utterances", [])]


def _tiers(doc: dict) -> tuple:
    """(xmin, xmax, [{name, kind, speaker, segs: [[a, b, label, path]]}]): tiers `words`, the utterance tier(s)
    (one per speaker; an utterance with words labelled with the aligner's line, else its text), `phones` (placed
    phones as realised, inserted ones, the fillers; a silence / pause is a gap); words / phones tiers only when
    some word is timed."""
    utts = doc["utterances"]
    times = [x for u in utts for o in [u] + (u.get("words") or []) + (u.get("nonspeech") or [])
             + [p for w in u.get("words") or [] for p in w.get("phones") or []] for x in (o.get("start"), o.get("end"))
             if x is not None]
    xmax = doc["duration"] if "duration" in doc else (max(times) if times else 0.0)
    xmin = 0.0
    sps = speakers_of(doc)
    utiers = [{"name": name, "kind": "utterance", "speaker": sps[k] if k < len(sps) else None, "segs": segs}
              for k, (name, segs) in enumerate(
                  utt_tiers(doc, lambda u: aligner_line(doc, u) if u.get("words") else u.get("text", "")))]
    if any(timed(w) for u in utts for w in u.get("words") or []):
        ws, ph = [], []
        for ui, u in enumerate(utts):
            for wi, w in enumerate(u.get("words") or []):
                if timed(w):
                    ws.append([w["start"], w["end"], word_label(w), {"u": ui, "w": wi}])
                for pi, p in enumerate(w.get("phones") or []):
                    if timed(p):
                        ph.append([p["start"], p["end"], p["phone"], {"u": ui, "w": wi, "p": pi}])
            for ni, n in enumerate(u.get("nonspeech") or []):
                if timed(n) and n["kind"] == "filler":
                    ph.append([n["start"], n["end"], n["phone"], {"u": ui, "n": ni}])
        ws.sort(key=_by_time)
        ph.sort(key=_by_time)
        return xmin, xmax, ([{"name": "words", "kind": "words", "speaker": None, "segs": ws}] + utiers
                            + [{"name": "phones", "kind": "phones", "speaker": None, "segs": ph}])
    return xmin, xmax, utiers


def _cover(xmin: float, xmax: float, segs: list, tier: str) -> tuple:
    bounds, labels = [xmin], []
    c = xmin
    for a, b, s, *_ in segs:
        if a < c:
            raise AlignerDocError(f"TextGrid tier {tier!r}: {s!r} at {_t(a)} overlaps the interval before it", "overlap")
        if a > c:
            labels.append("")
            bounds.append(a)
        labels.append(s)
        bounds.append(b)
        c = b
    if xmax > c:
        labels.append("")
        bounds.append(xmax)
    return bounds, labels


def _tgq(s: str) -> str:
    return '"' + s.replace('"', '""') + '"'


def textgrid_from_view(view: dict) -> str:
    """The TextGrid text (Praat long text format) of interval tiers [{name, xmin, xmax, bounds, labels}]."""
    L = ['File type = "ooTextFile"', 'Object class = "TextGrid"', "", f"xmin = {fmt_exact(view['xmin'])}",
         f"xmax = {fmt_exact(view['xmax'])}", "tiers? <exists>", f"size = {len(view['tiers'])}", "item []:"]
    for k, t in enumerate(view["tiers"]):
        L += [f"    item [{k + 1}]:", '        class = "IntervalTier"', f"        name = {_tgq(t['name'])}",
              f"        xmin = {fmt_exact(t['xmin'])}", f"        xmax = {fmt_exact(t['xmax'])}",
              f"        intervals: size = {len(t['labels'])}"]
        for j, s in enumerate(t["labels"]):
            L += [f"        intervals [{j + 1}]:", f"            xmin = {fmt_exact(t['bounds'][j])}",
                  f"            xmax = {fmt_exact(t['bounds'][j + 1])}", f"            text = {_tgq(s)}"]
    return "\n".join(L) + "\n"


def to_textgrid(doc: dict) -> str:
    """The document's TextGrid (Praat long text format): interval tiers words, the utterance tier(s) (one per
    speaker), phones, each a cover of [0, duration] (a gap is an empty interval; deleted phones are not in it).
    A transcript-only document gives its utterance tier(s) only. Times as written in the document."""
    xmin, xmax, tiers = _tiers(doc)
    view = {"xmin": xmin, "xmax": xmax, "tiers": []}
    for t in tiers:
        bounds, labels = _cover(xmin, xmax, t["segs"], t["name"])
        view["tiers"].append({"name": t["name"], "xmin": xmin, "xmax": xmax, "bounds": bounds, "labels": labels})
    return textgrid_from_view(view)


def _cover_with_gaps(xmin: float, xmax: float, segs: list, tier: str, spans: list) -> list:
    """A tier's intervals as a cover of [xmin, xmax]: its objects, and gaps cut at the edges of `spans`
    ([a, b, path]), each gap with the path of the first span that holds it (None: none)."""
    cuts = sorted({x for a, b, _ in spans for x in (a, b)})
    out: list = []

    def gap(a, b):
        pts = [a] + [t for t in cuts if a < t < b] + [b]
        for i in range(len(pts) - 1):
            s = next((s for s in spans if s[0] <= pts[i] and pts[i + 1] <= s[1]), None)
            out.append([pts[i], pts[i + 1], "", dict(s[2]) if s is not None else None])

    c = xmin
    for a, b, s, path in segs:
        if a < c:
            raise AlignerDocError(f"TextGrid tier {tier!r}: {s!r} at {_t(a)} overlaps the interval before it", "overlap")
        if a > c:
            gap(c, a)
        out.append([a, b, s, path])
        c = b
    if xmax > c:
        gap(c, xmax)
    return out


def to_tiers(doc: dict) -> dict:
    """The same tiers as to_textgrid, for an editor: {"tiers": [{name, kind, speaker?, intervals}], "untimed"}.
    kind: "words", "utterance" (one tier per speaker; `speaker` when the utterances name one), "phones".
    intervals: [[start, end, label, path]], a cover of [0, duration] (else of [0, the last time]) in time order,
    gaps included (label ""). path: {"u"} (an utterance), {"u", "w"} (a word), {"u", "w", "p"} (a phone),
    {"u", "n"} (a filler of the utterance's nonspeech): the indices apply_edit takes. A gap's path: {"u"} when it
    lies inside a timed utterance (on the words tier: of the aligned_speaker, when the document names one),
    {"u", "w"} on the phones tier inside a timed word, else None; gaps are cut at those edges. untimed:
    [{path, label, start?, end?}], the words and phones lacking a start or an end (not deleted phones), in
    document order."""
    xmin, xmax, tiers = _tiers(doc)
    uspans: list = []
    wspans: list = []
    untimed: list = []

    def item(path, label, o):
        x = {"path": path, "label": label}
        for k in ("start", "end"):
            if k in o:
                x[k] = o[k]
        return x

    for ui, u in enumerate(doc["utterances"]):
        if timed(u) and ("aligned_speaker" not in doc or u.get("speaker") == doc["aligned_speaker"]):
            uspans.append([u["start"], u["end"], {"u": ui}])
        for wi, w in enumerate(u.get("words") or []):
            if timed(w):
                wspans.append([w["start"], w["end"], {"u": ui, "w": wi}])
            else:
                untimed.append(item({"u": ui, "w": wi}, word_label(w), w))
            for pi, p in enumerate(w.get("phones") or []):
                if not timed(p) and "deleted" not in p:
                    untimed.append(item({"u": ui, "w": wi, "p": pi}, p["phone"], p))
    out = []
    for t in tiers:
        d: dict = {"name": t["name"], "kind": t["kind"]}
        if t["speaker"] is not None:
            d["speaker"] = t["speaker"]
        spans = uspans if t["kind"] == "words" else (wspans + uspans if t["kind"] == "phones" else [])
        d["intervals"] = _cover_with_gaps(xmin, xmax, t["segs"], t["name"], spans)
        out.append(d)
    return {"tiers": out, "untimed": untimed}


# ---------------------------------------------------------------------------
# Editing (docs/mzd/EDITING.md)
# ---------------------------------------------------------------------------

def _edit_err(code: str, m: str) -> AlignerDocError:
    return AlignerDocError(f"aligner-doc edit: {m}", code)


def _is_num(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _is_idx(x: Any) -> bool:
    return _is_int(x) or (isinstance(x, float) and x.is_integer())


def _has_ws(s: str) -> bool:
    return any(ch in _WS for ch in s)


def _js(x: Any) -> str:
    """A value as the error text shows it (JSON-like)."""
    import json
    try:
        return json.dumps(x)
    except (TypeError, ValueError):
        return repr(x)


def _check_phone(sym: Any) -> str:
    if not isinstance(sym, str) or sym == "" or _has_ws(sym):
        raise _edit_err("bad_edit", f"phone {_js(sym)}: one symbol, no spaces")
    if sym in (GAP, SILENCE):
        raise _edit_err("bad_edit", f"{sym!r} is not a phone")
    return sym


def _check_word(s: Any) -> str:
    if not isinstance(s, str) or s == "" or _has_ws(s):
        raise _edit_err("bad_edit", f"word {_js(s)}: one word, no spaces")
    return s


def _check_time(x: Any, what: str):
    if not _is_num(x):
        raise _edit_err("bad_edit", f"{what} {_js(x)} is not a number")
    return x


def _times_of(o: dict) -> list:
    return [o[k] for k in ("start", "end") if o.get(k) is not None]


def _span_in(o: dict, span: tuple) -> tuple:
    return (o["start"] if "start" in o else span[0], o["end"] if "end" in o else span[1])


_LEVEL_NAMES = {"u": "an utterance", "w": "a word", "p": "a phone", "n": "a nonspeech entry"}


def _resolve(doc: dict, path: Any, levels: tuple) -> dict:
    """path -> {level: "u" | "w" | "p" | "n", u, w, p (the objects), wi, pi, obj, span (the parent span the object
    lies in), sibs (its siblings, itself included), at (its index among them)}."""
    if (not isinstance(path, dict) or any(k not in ("u", "w", "p", "n") for k in path)
            or not _is_idx(path.get("u"))):
        raise _edit_err("bad_path", f"path {_js(path)}")
    utts = doc.get("utterances") or []
    ui = int(path["u"])
    if ui < 0 or ui >= len(utts):
        raise _edit_err("bad_path", f"no utterance {ui}")
    u = utts[ui]
    r: dict = {"u": u, "ui": ui, "level": "u"}
    top = (0, doc["duration"] if "duration" in doc else math.inf)
    uspan = _span_in(u, top)
    if "n" in path:
        if "w" in path or "p" in path or not _is_idx(path["n"]):
            raise _edit_err("bad_path", f"path {_js(path)}")
        ns = u.get("nonspeech") or []
        ni = int(path["n"])
        if ni < 0 or ni >= len(ns):
            raise _edit_err("bad_path", f"no nonspeech {ni} in utterance {ui}")
        r.update(level="n", obj=ns[ni], span=uspan, sibs=ns, at=ni)
    elif "w" in path:
        words = u.get("words") or []
        if not _is_idx(path["w"]) or not 0 <= int(path["w"]) < len(words):
            raise _edit_err("bad_path", f"no word {_js(path['w'])} in utterance {ui}")
        wi = int(path["w"])
        w = words[wi]
        r.update(level="w", w=w, wi=wi, obj=w, span=uspan, sibs=words, at=wi)
        if "p" in path:
            ph = w.get("phones") or []
            if not _is_idx(path["p"]) or not 0 <= int(path["p"]) < len(ph):
                raise _edit_err("bad_path", f"no phone {_js(path['p'])} in word {wi} of utterance {ui}")
            pi = int(path["p"])
            r.update(level="p", p=ph[pi], pi=pi, obj=ph[pi], span=_span_in(w, uspan), sibs=ph, at=pi)
    elif "p" in path:
        raise _edit_err("bad_path", f"path {_js(path)}: a phone needs its word (w)")
    else:
        same = [(x, j) for j, x in enumerate(utts) if x.get("speaker") == u.get("speaker")]
        r.update(obj=u, span=top, sibs=[x for x, _ in same], at=[j for _, j in same].index(ui))
    if r["level"] not in levels:
        raise _edit_err("bad_path", f"path {_js(path)}: this edit takes " + " or ".join(_LEVEL_NAMES[x] for x in levels))
    return r


def _neighbours(sibs: list, before: int, after: int) -> tuple:
    """The times of the siblings before index `before` and from index `after` on."""
    return ([x for o in sibs[:before] for x in _times_of(o)], [x for o in sibs[after:] for x in _times_of(o)])


def _inside(span: tuple, a, b) -> None:
    if a < span[0] or b > span[1]:
        hi = "end" if span[1] == math.inf else _t(span[1])
        raise _edit_err("outside", f"{_t(a)}..{_t(b)} is outside its parent's {_t(span[0])}..{hi}")


def _no_overlap(prev: list, nxt: list, a, b) -> None:
    if any(x > a for x in prev) or any(x < b for x in nxt):
        raise _edit_err("overlap", f"{_t(a)}..{_t(b)} overlaps or crosses a placed neighbour")


def _set_given(doc: dict, obj: dict, edge: str, x) -> None:
    """Set obj's edge to x, set by the user: `<edge>_by: "given"`, left out when the object's own source already
    says given."""
    obj[edge] = x
    obj.pop(f"{edge}_by", None)
    if time_source(doc, obj, edge) != "given":
        obj[f"{edge}_by"] = "given"


def _from_phones(w: dict) -> None:
    """Rule d: the word's pron from its phones (non-deleted, in order), slots implicit, by marks cleared; the form
    keys go."""
    kept = [p for p in w.get("phones") or [] if "deleted" not in p]
    for k in ("pron_used", "token", "form_from", "form_rules", "form_source", "other_forms", "slots"):
        w.pop(k, None)
    if kept:
        for p in kept:
            p.pop("by", None)
        w["pron"] = [" ".join(p["phone"] for p in kept)]
        w["phones"] = kept
    else:
        w.pop("pron", None)
        w.pop("phones", None)


def _words_text(u: dict) -> str:
    return " ".join(word_text(w) for w in u.get("words") or [])


def _follow(u: dict, old_text: str) -> None:
    """Rule f: an utterance text that spelled its old words follows the new ones."""
    if "text" in u and u["text"] == old_text:
        u["text"] = _words_text(u)


def _copy_edge(doc: dict, dst: dict, src: dict, edge: str) -> None:
    """dst's edge becomes src's, with src's source (dst.<edge>_by where dst's own source would differ); none: it
    goes."""
    dst.pop(f"{edge}_by", None)
    if edge not in src:
        dst.pop(edge, None)
        return
    dst[edge] = src[edge]
    s = time_source(doc, src, edge)
    if time_source(doc, dst, edge) != s:
        dst[f"{edge}_by"] = s


def _side_of(o: dict, x) -> Optional[str]:
    """The side of time x an object lies on: "L" (its times <= x, one < x), "R" (>= x, one > x), "X" (across x),
    None (no time, or only x itself)."""
    ts = _times_of(o)
    lo, hi = any(t < x for t in ts), any(t > x for t in ts)
    return "X" if lo and hi else ("L" if lo else ("R" if hi else None))


def _split_index(items: list, x, code: str, what: str) -> int:
    """Where a sequence splits at time x: items[:k] left, items[k:] right. An item across x: error `code`; one
    without a side goes with its nearest item that has one (in order; a tie, or none at all: the left)."""
    last_l, first_r = -1, -1
    for i, o in enumerate(items):
        s = _side_of(o, x)
        if s == "X":
            raise _edit_err(code, f"{_t(x)} falls inside {what} {i}")
        if s == "L":
            last_l = i
        elif s == "R" and first_r < 0:
            first_r = i
    if first_r < 0:
        return len(items)
    if last_l < 0:
        return 0
    return (last_l + first_r) // 2 + 1


def _move_target(doc: dict, t: Any) -> dict:
    """One target of a move: {path, edge} -> the resolved object."""
    if not isinstance(t, dict) or any(k not in ("path", "edge") for k in t):
        raise _edit_err("bad_edit", f"move target {_js(t)}: {{path, edge}}")
    if t.get("edge") not in ("start", "end"):
        raise _edit_err("bad_edit", f"edge {_js(t.get('edge'))} (start or end)")
    r = _resolve(doc, t.get("path"), ("u", "w", "p", "n"))
    if r["level"] == "p" and "deleted" in r["obj"]:
        raise _edit_err("deleted", "a deleted phone has no times (restore it)")
    return r


def _absorb(doc: dict, slot_path: dict, tgt_path: dict, direction: str, freed: tuple) -> None:
    """Rule k: the realiser takes over the freed span of a placed slot: its edge facing the slot goes to the slot's
    far edge (given); across a word boundary the two words' shared edge moves with it (a word left with no time:
    untimed)."""
    near, far = ("start", "end") if direction == "next" else ("end", "start")
    x = freed[0] if direction == "next" else freed[1]
    t = _resolve(doc, tgt_path, ("p",))
    _set_given(doc, t["p"], near, x)
    checks = [tgt_path]
    if tgt_path["w"] != slot_path["w"]:
        sw = t["u"]["words"][slot_path["w"]]
        if near in t["w"]:
            _set_given(doc, t["w"], near, x)
            checks.append({"u": tgt_path["u"], "w": tgt_path["w"]})
        if far in sw:
            other = sw.get(near)
            if other is not None and other == x:
                for k in ("start", "end", "start_by", "end_by"):
                    sw.pop(k, None)
            else:
                _set_given(doc, sw, far, x)
                checks.append({"u": slot_path["u"], "w": slot_path["w"]})
    for c in checks:
        _check_placed(_resolve(doc, c, ("w", "p")))
    a, b = t["p"]["start"], t["p"]["end"]
    for n in t["u"].get("nonspeech") or []:
        if "start" in n and "end" in n and n["start"] < b and n["end"] > a:
            raise _edit_err("overlap", f"{_t(a)}..{_t(b)} would cover a {n.get('kind')} at {_t(n['start'])}..{_t(n['end'])}")


def _check_placed(r: dict) -> None:
    """The checks on an object after a move (rule g): order, outside, overlap, children."""
    o = r["obj"]
    ts = _times_of(o)
    if "start" in o and "end" in o and not o["start"] < o["end"]:
        raise _edit_err("order", f"start {_t(o['start'])} must stay before end {_t(o['end'])}")
    a, b = ts[0], ts[-1]
    _inside(r["span"], a, b)
    prev, nxt = _neighbours(r["sibs"], r["at"], r["at"] + 1)
    _no_overlap(prev, nxt, a, b)
    if r["level"] == "u":
        kids = ((o.get("words") or []) + (o.get("nonspeech") or [])
                + [p for w in o.get("words") or [] for p in w.get("phones") or []])
    elif r["level"] == "w":
        kids = o.get("phones") or []
    else:
        kids = []
    kt = [t for k in kids for t in _times_of(k)]
    if ("start" in o and any(t < o["start"] for t in kt)) or ("end" in o and any(t > o["end"] for t in kt)):
        raise _edit_err("children", f"{_t(a)}..{_t(b)} would leave a timed child outside")


def _span_text(span: tuple) -> str:
    return f"{_t(span[0])}..{'end' if span[1] == math.inf else _t(span[1])}"


def _relabel_phone(w: dict, pi: int, sym: str) -> None:
    """Rule a: phone `pi` of word `w` gets symbol `sym` (by "person" when it differs from its slot; back to the
    slot: no by)."""
    p = w["phones"][pi]
    if sym == p["phone"]:
        return
    slots = slots_of(w)
    p["phone"] = sym
    if slots is not None:
        if slots[pi] != GAP and sym == slots[pi]:
            p.pop("by", None)
        else:
            p["by"] = "person"


def _into_pairs(doc: dict) -> list:
    """Every phone with `into` and the phone it names (None: none): [(phone, target)]."""
    out = []
    for u in doc.get("utterances") or []:
        for wi, w in enumerate(u.get("words") or []):
            for pi, p in enumerate(w.get("phones") or []):
                if "into" not in p:
                    continue
                a = adjacent_phone(u, wi, pi, p["into"]) if p["into"] in INTO else None
                out.append((p, None if a is None else u["words"][a[0]]["phones"][a[1]]))
    return out


def _settle_into(doc: dict, before: list, keep: Optional[dict]) -> None:
    """Rule k: after an edit, an `into` that no longer names the same placed phone goes (`keep`: the slot just
    coalesced)."""
    was = {id(p): (p, t) for p, t in before}
    for p, t in _into_pairs(doc):
        if p is keep:
            continue
        w = was.get(id(p))
        if t is None or "deleted" in t or w is None or w[0] is not p or w[1] is not t:
            del p["into"]


def apply_edit(doc: dict, edit: dict, session: dict) -> dict:
    """A NEW document: `doc` with one edit applied (`doc` is not changed), logged under `session` {who, tool, at}
    in the top-level `edits` list. Raises AlignerDocError (a ValueError) with `code` (docs/mzd/EDITING.md). The
    result is validated."""
    if not isinstance(session, dict) or any(not isinstance(session.get(k), str) for k in ("who", "tool", "at")):
        raise _edit_err("bad_session", "session needs who, tool and at (strings)")
    if not isinstance(edit, dict) or not isinstance(edit.get("kind"), str):
        raise _edit_err("bad_edit", "an edit is {kind, path, ...}")
    out = copy.deepcopy(doc)
    e = edit
    kind = e["kind"]
    before = _into_pairs(out)
    keep = None
    if kind == "move":
        if "path" in e or "edge" in e:
            raise _edit_err("bad_edit", 'a move is {kind: "move", targets: [{path, edge}], time}')
        x = _check_time(e.get("time"), "time")
        targets = e.get("targets")
        if not isinstance(targets, list) or not targets:
            raise _edit_err("bad_edit", "targets: a non-empty list of {path, edge}")
        rs = [(_move_target(out, t), t) for t in targets]
        for r, t in rs:
            _set_given(out, r["obj"], t["edge"], x)
        for _, t in rs:
            _check_placed(_resolve(out, t["path"], ("u", "w", "p", "n")))
    elif kind == "utt_add":
        sp = e.get("speaker")
        if sp is not None and not isinstance(sp, str):
            raise _edit_err("bad_edit", "speaker must be a string (or left out)")
        if not isinstance(e.get("text"), str):
            raise _edit_err("bad_edit", "text must be a string")
        a, b = _check_time(e.get("start"), "start"), _check_time(e.get("end"), "end")
        if not a < b:
            raise _edit_err("order", f"start {_t(a)} must be before end {_t(b)}")
        _inside((0, out["duration"] if "duration" in out else math.inf), a, b)
        utts = out["utterances"]
        prev, nxt = -1, len(utts)
        for j, x in enumerate(utts):
            if x.get("speaker") != sp:
                continue
            xs = _times_of(x)
            if not xs:
                continue
            if all(t <= a for t in xs):
                prev = j
            elif all(t >= b for t in xs):
                if nxt == len(utts):
                    nxt = j
            else:
                raise _edit_err("overlap", f"{_t(a)}..{_t(b)} overlaps utterance {j} of the same speaker")
        if nxt < prev:
            raise _edit_err("overlap", f"{_t(a)}..{_t(b)} crosses the same speaker's utterances")
        pos = nxt
        for j in range(prev + 1, nxt):
            xs = _times_of(utts[j])
            if xs and xs[0] > a:
                pos = j
                break
        nu: dict = {}
        if sp is not None:
            nu["speaker"] = sp
        nu["text"] = e["text"]
        _set_given(out, nu, "start", a)
        _set_given(out, nu, "end", b)
        utts.insert(pos, nu)
    elif kind == "utt_remove":
        r = _resolve(out, e.get("path"), ("u",))
        del out["utterances"][r["ui"]]
    elif kind == "utt_split":
        r = _resolve(out, e.get("path"), ("u",))
        u = r["u"]
        x = _check_time(e.get("time"), "time")
        span = _span_in(u, r["span"])
        if not span[0] < x < span[1]:
            raise _edit_err("outside", f"{_t(x)} is not inside the utterance's {_span_text(span)}")
        words = u.get("words") or []
        kw = _split_index(words, x, "splits_word", "word")
        # a silence / pause across the time is cut in two there; a filler across it is refused like a word
        ns: list = []
        for n in u.get("nonspeech") or []:
            if n.get("kind") != "filler" and _side_of(n, x) == "X":
                a, b = copy.deepcopy(n), copy.deepcopy(n)
                a.pop("substates", None)
                b.pop("substates", None)
                _set_given(out, a, "end", x)
                _set_given(out, b, "start", x)
                ns += [a, b]
            else:
                ns.append(n)
        kn = _split_index(ns, x, "splits_word", "nonspeech entry")
        if "text" in u and u["text"] != _words_text(u):
            raise _edit_err("text_unsplittable", "the utterance's text does not spell its words (set the halves' "
                                                 "texts with utt_text)")
        right = copy.deepcopy(u)
        if "words" in u:
            u["words"], right["words"] = words[:kw], words[kw:]
        if "nonspeech" in u:
            u["nonspeech"], right["nonspeech"] = ns[:kn], ns[kn:]
        _set_given(out, u, "end", x)
        _set_given(out, right, "start", x)
        if "text" in u:
            u["text"], right["text"] = _words_text(u), _words_text(right)
        out["utterances"].insert(r["ui"] + 1, right)
    elif kind == "utt_merge":
        r = _resolve(out, e.get("path"), ("u",))
        u = r["u"]
        utts = out["utterances"]
        nj = next((j for j in range(r["ui"] + 1, len(utts)) if utts[j].get("speaker") == u.get("speaker")), -1)
        if nj < 0:
            raise _edit_err("not_adjacent", "no next utterance of the same speaker")
        nx = utts[nj]
        if "text" in u or "text" in nx:
            u["text"] = " ".join(s for s in (plain_text(u), plain_text(nx)) if s != "")
        if "words" in u or "words" in nx:
            u["words"] = (u.get("words") or []) + (nx.get("words") or [])
        if "nonspeech" in u or "nonspeech" in nx:
            u["nonspeech"] = (u.get("nonspeech") or []) + (nx.get("nonspeech") or [])
        _copy_edge(out, u, nx, "end")
        del utts[nj]
    elif kind == "word_split":
        r = _resolve(out, e.get("path"), ("w",))
        w = r["w"]
        x = _check_time(e.get("time"), "time")
        if not isinstance(e.get("words"), list) or len(e["words"]) != 2:
            raise _edit_err("bad_edit", "words: [left, right]")
        lw, rw = (_check_word(s) for s in e["words"])
        span = _span_in(w, r["span"])
        if not span[0] < x < span[1]:
            raise _edit_err("outside", f"{_t(x)} is not inside the word's {_span_text(span)}")
        phones = w.get("phones") or []
        k = _split_index(phones, x, "splits_phone", "phone")
        old = _words_text(r["u"])
        right = copy.deepcopy(w)
        w["word"] = lw
        right["word"] = rw
        if "phones" in w:
            w["phones"], right["phones"] = phones[:k], phones[k:]
        _set_given(out, w, "end", x)
        _set_given(out, right, "start", x)
        _from_phones(w)
        _from_phones(right)
        r["u"]["words"].insert(r["wi"] + 1, right)
        _follow(r["u"], old)
    elif kind == "word_merge":
        r = _resolve(out, e.get("path"), ("w",))
        w = r["w"]
        word = _check_word(e.get("word"))
        words = r["u"]["words"]
        if r["wi"] + 1 >= len(words):
            raise _edit_err("not_adjacent", "no next word in the utterance")
        nx = words[r["wi"] + 1]
        old = _words_text(r["u"])
        w["word"] = word
        if "phones" in w or "phones" in nx:
            w["phones"] = (w.get("phones") or []) + (nx.get("phones") or [])
        if "flags" in w or "flags" in nx:
            f = list(w.get("flags") or [])
            for s in nx.get("flags") or []:
                if s not in f:
                    f.append(s)
            w["flags"] = f
        _copy_edge(out, w, nx, "end")
        del words[r["wi"] + 1]
        _from_phones(w)
        _follow(r["u"], old)
    elif kind == "ratify":
        r = _resolve(out, e.get("path"), ("u", "w", "p", "n"))
        o = r["obj"]
        if r["level"] == "p" and "deleted" in o:
            raise _edit_err("deleted", "a deleted phone has no times")
        edges = [k for k in ("start", "end") if k in o]
        if not edges:
            raise _edit_err("untimed", "nothing to ratify: the object has no times")
        for k in edges:
            if time_source(out, o, k) != "given":
                o[f"{k}_by"] = "ratified"
    elif kind == "relabel":
        r = _resolve(out, e.get("path"), ("p",))
        p = r["p"]
        sym = _check_phone(e.get("phone"))
        if "deleted" in p:
            raise _edit_err("deleted", "a deleted phone is not relabelled (restore it first)")
        _relabel_phone(r["w"], r["pi"], sym)
    elif kind == "delete":
        r = _resolve(out, e.get("path"), ("p",))
        p, w = r["p"], r["w"]
        if "deleted" in p:
            raise _edit_err("deleted", "the phone is already deleted")
        slots = slots_of(w)
        if slots is not None and slots[r["pi"]] == GAP:
            del w["phones"][r["pi"]]
            del slots[r["pi"]]
            if GAP in slots:
                w["slots"] = " ".join(slots)
            else:
                w.pop("slots", None)
        else:
            p["deleted"] = "person"
            for k in ("start", "end", "substates", "start_by", "end_by"):
                p.pop(k, None)
    elif kind == "restore":
        r = _resolve(out, e.get("path"), ("p",))
        p = r["p"]
        if "deleted" not in p:
            raise _edit_err("not_deleted", "the phone is not deleted")
        a, b = _check_time(e.get("start"), "start"), _check_time(e.get("end"), "end")
        if not a < b:
            raise _edit_err("order", f"start {_t(a)} must be before end {_t(b)}")
        _inside(r["span"], a, b)
        prev, nxt = _neighbours(r["sibs"], r["at"], r["at"] + 1)
        _no_overlap(prev, nxt, a, b)
        del p["deleted"]
        p.pop("into", None)
        _set_given(out, p, "start", a)
        _set_given(out, p, "end", b)
    elif kind == "insert":
        r = _resolve(out, e.get("path"), ("w",))
        w = r["w"]
        sym = _check_phone(e.get("phone"))
        a, b = _check_time(e.get("start"), "start"), _check_time(e.get("end"), "end")
        pron = w.get("pron") or []
        # a word with pron but no phones gets one untimed phone per slot first (one phone per slot)
        phones = (w.get("phones") or []) if (w.get("phones") or not pron) else [{"phone": s} for s in slots_of(w)]
        after = e.get("after")
        if not _is_idx(after) or not -1 <= after < len(phones):
            raise _edit_err("bad_edit", f"after {_js(after)}: a phone index or -1")
        after = int(after)
        if not a < b:
            raise _edit_err("order", f"start {_t(a)} must be before end {_t(b)}")
        _inside(_span_in(w, r["span"]), a, b)
        prev, nxt = _neighbours(phones, after + 1, after + 1)
        _no_overlap(prev, nxt, a, b)
        np_: dict = {"phone": sym, "by": "person"}
        _set_given(out, np_, "start", a)
        _set_given(out, np_, "end", b)
        phones.insert(after + 1, np_)
        if pron:
            slots = slots_of(w)
            slots.insert(after + 1, GAP)
            w["slots"] = " ".join(slots)
            w["phones"] = phones
        else:
            w["phones"] = phones
            _from_phones(w)
    elif kind == "word_text":
        r = _resolve(out, e.get("path"), ("w",))
        text = _check_word(e.get("text"))
        old = _words_text(r["u"])
        r["w"]["word"] = text
        _from_phones(r["w"])
        _follow(r["u"], old)
    elif kind == "word_add":
        r = _resolve(out, e.get("path"), ("u",))
        u = r["u"]
        word = _check_word(e.get("word"))
        a, b = _check_time(e.get("start"), "start"), _check_time(e.get("end"), "end")
        if "aligned_speaker" in out and u.get("speaker") != out["aligned_speaker"]:
            raise _edit_err("speaker", f"only the aligned speaker's ({out['aligned_speaker']}) utterances have words")
        if not a < b:
            raise _edit_err("order", f"start {_t(a)} must be before end {_t(b)}")
        _inside(_span_in(u, r["span"]), a, b)
        words = u.get("words") or []
        pos = 0
        for j, w in enumerate(words):
            ts = _times_of(w)
            if not ts:
                continue
            if all(x <= a for x in ts):
                pos = j + 1
            elif not all(x >= b for x in ts):
                raise _edit_err("overlap", f"{_t(a)}..{_t(b)} overlaps word {j}")
        if (any(x > a for w in words[:pos] for x in _times_of(w))
                or any(x < b for w in words[pos:] for x in _times_of(w))):
            raise _edit_err("overlap", f"{_t(a)}..{_t(b)} crosses a timed word")
        old = _words_text(u)
        nw: dict = {"word": word}
        _set_given(out, nw, "start", a)
        _set_given(out, nw, "end", b)
        words.insert(pos, nw)
        u["words"] = words
        _follow(u, old)
    elif kind == "word_remove":
        r = _resolve(out, e.get("path"), ("w",))
        old = _words_text(r["u"])
        del r["u"]["words"][r["wi"]]
        _follow(r["u"], old)
    elif kind == "coalesce":
        r = _resolve(out, e.get("path"), ("p",))
        p = r["p"]
        if e.get("with") not in INTO:
            raise _edit_err("bad_edit", f"with {_js(e.get('with'))} (next or prev)")
        sym = _check_phone(e["phone"]) if "phone" in e else None
        slots = slots_of(r["w"])
        if slots is not None and slots[r["pi"]] == GAP:
            raise _edit_err("inserted", "an inserted phone has no slot to keep (delete it)")
        a = adjacent_phone(r["u"], r["wi"], r["pi"], e["with"])
        if a is None:
            raise _edit_err("not_adjacent", f"no {e['with']} phone in the utterance")
        tw = r["u"]["words"][a[0]]
        if "deleted" in tw["phones"][a[1]]:
            raise _edit_err("deleted", f"the {e['with']} phone is deleted (a slot is realised by a placed phone)")
        freed = (p["start"], p["end"]) if "start" in p and "end" in p else None
        p["deleted"] = "person"
        for k in ("start", "end", "substates", "start_by", "end_by"):
            p.pop(k, None)
        p["into"] = e["with"]
        if sym is not None:
            _relabel_phone(tw, a[1], sym)
        if freed is not None:
            _absorb(out, e["path"], {"u": e["path"]["u"], "w": a[0], "p": a[1]}, e["with"], freed)
        keep = p
    elif kind == "uncoalesce":
        r = _resolve(out, e.get("path"), ("p",))
        p = r["p"]
        if "deleted" not in p:
            raise _edit_err("not_deleted", "the phone is not deleted")
        if "into" not in p:
            raise _edit_err("not_coalesced", "the slot is not realised by a neighbour (it has no into)")
        del p["into"]
    elif kind == "utt_text":
        r = _resolve(out, e.get("path"), ("u",))
        if not isinstance(e.get("text"), str):
            raise _edit_err("bad_edit", "text must be a string")
        r["u"]["text"] = e["text"]
    else:
        raise _edit_err("bad_edit", f"kind {_js(kind)} (move, relabel, delete, restore, insert, word_text, "
                                    "word_add, word_remove, word_split, word_merge, utt_text, utt_add, utt_remove, "
                                    "utt_split, utt_merge, ratify, coalesce, uncoalesce)")
    _settle_into(out, before, keep)
    log = out.get("edits") or []
    last = log[-1] if log else None
    if last is not None and last.get("who") == session["who"] and last.get("tool") == session["tool"]:
        last["changes"] += 1
    else:
        log.append({"who": session["who"], "tool": session["tool"], "at": session["at"], "changes": 1})
    out["edits"] = log
    validate(out)
    return out
