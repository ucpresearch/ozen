# Review mode — shared spec (v4)

Shared by desktop Ozen (`ozen/review/`) and ozen-web (`src/lib/review/`).
Keep `REVIEW_SPEC.md`, `review.json` and `review_cases.json` identical in
both repos; each implementation runs `review_cases.json` in its tests.

**Use case.** A pipeline produced a table, one token per row (audio file,
TextGrid, time or interval, label, measured values), and some values look
wrong. Review mode steps through the rows: each row opens its recording at
that token, shows the table's values next to Ozen's own at that time, and
lets the user flag the row and comment on it. The output is the same table
with the review columns filled in.

Optionally Ozen's own values at each row's time are recorded too
(`ozen_*` columns, §7), and the measurement time can be moved
(`review_time`).

**v2: boundary review.** A row may name an interval of its TextGrid (a
`tier` column with start and end; §10). Then the thing reviewed is the
boundaries themselves ("verify the boundaries of every /s/", an aligner's
least certain words): moving them in the editor writes the corrected times
to `review_start` / `review_end`, and the edited TextGrids are a second
output. v1 tables (no `tier` column) behave exactly as before.

**v3: row tags.** A `flags` / `tags` column (§2, §3) holds the pipeline's
own marks for a row (e.g. an aligner's `low_fit`: an utterance whose
transcript fits the audio poorly). Ozen shows them and filters by them; a
table without such a column behaves as in v2. (Before v3 such a column was
an ordinary value column.)

**v4: comment lines.** Lines starting with `#` before the header line are
comments (§1): Ozen's own exports put the engines, their versions and
settings there. They are kept and written back at the top of the output
(§7). A table without them behaves as in v3. (Before v4 such a line was
read as the header.)

## 1. Reading the table

- UTF-8; a leading BOM is dropped. Line ends `\n` or `\r\n`.
- **Comment lines**: before the header, a line whose first character is `#`
  is a comment. It is skipped, and kept (without its line end) in the
  table's `comments`, in order. Only lines before the header: a `#` line
  after it is an ordinary record.
- The **header line** is the first line that is neither blank (blank =
  empty, or only spaces and tabs) nor a comment.
- Delimiter, from the header line only: whichever of tab, `,`, `;` occurs
  most often outside quotes; ties go tab > `,` > `;`. No delimiter at all = a
  one-column table, whose delimiter is `,` when the file name ends in `.csv`
  (any case) and tab otherwise.
- A `"` opens a quoted field only at the start of a cell (spaces before it
  are dropped); anywhere else it is an ordinary character. Inside quotes,
  `""` is a literal quote and the delimiter and newlines are ordinary;
  characters after the closing quote, up to the delimiter, are kept. A
  quote still open at the end of the text rejects the table
  (`unterminated_quote`).
- Records whose cells are all unquoted and empty after trimming (blank
  lines, lines of only delimiters) are skipped. Header cells are trimmed;
  data cells are kept verbatim except that a cell's surrounding whitespace
  is trimmed when the cell was not quoted.
- **Row names** (R's `write.table`): when every data row has exactly one
  cell more than the header, and not every data row's last cell is empty
  (that would be a trailing delimiter), an empty header cell `""` is
  inserted first.
- Short rows are padded with `""`; cells past the header are dropped.
- The header must have at least one cell and there must be at least one data
  row.

## 2. Column roles

A header's **key** is: lowercased, trimmed, every run of whitespace, `-`
or `.` replaced by `_`.

Roles are taken in `review.json` order (`audio`, `textgrid`, `tier`,
`time`, `start`, `end`, `label`, `id`, `tags`). For each role, walk its aliases in order and
take the first column whose key equals the alias and that has no role yet.
Columns whose key starts with `review_` or `ozen_` never get a role.

Requirements: `time`, or both `start` and `end`. Otherwise the table is
rejected (`missing_time`). `audio` is optional: without it every row refers
to the recording that is already open ("single-recording table", e.g. measurements exported
from one recording).

The user may override any role in the UI; the detection is only a default.

**Review columns.** `review_flag`, `review_comment`, `review_time`,
`review_start` and `review_end` (keys) are read back if present — that is how a review resumes — and
written in place; if absent they are appended (§7). `ozen_*` columns are
read back too: a column's **name** is its trimmed header without the first
5 characters (`ozen_F1` → `F1`, `Ozen F1` → `F1`; the first column wins for
a repeated name), and a row whose `ozen_time` cell is not empty has a
record of every `ozen_*` cell by name (the time's name is `time`). They are
written in place or appended (§7). When several columns share a key, the
first is the one read and written; the others are kept as they are.

**Value columns.** Every column with no role and not a `review_*` or
`ozen_*` column.

## 3. Rows

- `time`, `start`, `end` parse as numbers when the trimmed cell matches
  `^[+-]?([0-9]+\.?[0-9]*|\.[0-9]+)([eE][+-]?[0-9]+)?$` (ASCII digits only;
  so no `,` decimals, `NA`, `inf`, hex or `_`) and the value is finite
  (`1e999` is missing); anything else, including empty, is missing.
- A row is **invalid** (`bad_time`) when it has neither a time nor both start
  and end, or when `end < start`. Invalid rows are listed but not opened.
- `flag` is read from `review_flag`: trimmed and lowercased; anything that
  is not a known flag value → `""` (unreviewed). Such a cell is kept on
  write until the row is flagged (§7).
- `review_time` is read from `review_time` as a number (same rule as
  `time`), else missing. It does not affect validity.
- `tier`: the `tier` cell, trimmed ('' without the column).
- `tags` (v3): the `tags` cell split on runs of whitespace, `,` and `;`,
  empty pieces dropped, each kept once in the order of its first
  appearance (`[]` without the column). Tags are what the pipeline says
  about the row (`low_fit`, `moved`, ...), never the user's verdict, which
  is the flag (§7). Each tag is shown on its row (a badge), and the row
  filter offers every tag present in the table ("Tag: low_fit": the rows
  that carry it) next to the flags. The column is written back unchanged.
- The **reviewed bounds** are `review_start` and `review_end` as numbers
  when both are, and end ≥ start; otherwise none. They do not affect
  validity.

## 4. Pairing values with overlays

A value column is **paired** with an overlay-registry column (`column` /
`columns` in `overlays.json`) when its key equals the registry column's key
(e.g. `F1`↔`F1`, `hnr`↔`HNR`) or appears in `pair_aliases` for it (`F0`↔
`Pitch`). Paired columns show "table / Ozen / difference" at the row's time
and, when the overlay's scale is `hz` or `log_pitch`, a reference mark on the
spectrogram. Registry columns are taken in registry order; each pairs with
the first still-unpaired value column (in column order) whose key matches
its own key or one of its `pair_aliases`. So each value column pairs with at
most one registry column and vice versa. The user may change pairings in
the UI.

## 5. Resolving files

Input: the cell (`ref`), the table's own location (`base`: a directory or a
URL, may be unknown), and on platforms without filesystem access a **pool**:
the files the user picked, as `/`-separated relative paths (a folder pick
gives `folder/sub/file.wav`).

1. Trim `ref`. Empty → `empty`. Starting with `http://` / `https://` (any
   case) → that URL as-is (`url`).
2. Normalise: `\` → `/`. A leading `file://` (any case) is dropped and the
   rest percent-decoded (left as it is if that fails); `file://host/…`
   becomes `//host/…` and `file:///C:/…` becomes `C:/…`. A leading `//` (a
   UNC path, `\\server\share\…`) is kept; other repeated `/` collapse.
   Drop `.` segments. A path is **absolute** when it starts with `/` or a
   drive (`C:/`).
3. Relative `ref` and `base` a URL with a host → each segment of `ref`
   percent-encoded (UTF-8; everything except `A–Z a–z 0–9 - . _ ~`), then
   resolved against `base` (`url`). So `my file#1.wav` →
   `my%20file%231.wav`. A `base` that is not such a URL counts as unknown.
4. With filesystem access (`exists`): `ref` if absolute and it exists; else
   `base + "/" + ref` if `ref` is relative, `base` is a directory and it
   exists (`file`).
5. Pool match (`pool`). If `ref` is relative and the table is itself one
   of the pool's files, in directory `D` (`poolBase`): the pool path equal
   to `D/ref` (`..` resolved; case-insensitive), if there is exactly one.
   Otherwise split `ref` and each pool path into segments. A
   pool path is a candidate when its last segment equals `ref`'s last segment,
   case-insensitively. Its score is the number of trailing segments that are
   equal (case-insensitively). The highest score wins; among equal scores,
   one that matches the basename exactly (case-sensitively) wins; if still
   tied → `ambiguous` (report the candidates in pool order; the UI lets
   the user pick).
6. Nothing found → `missing`.

**Companion TextGrid** (no `textgrid` column, or an empty cell): the
annotation with the audio's stem, a `.mzd` document (§12) when there is
one, else a TextGrid; each is looked for as follows, `.mzd` first (a tie
among `.mzd` candidates is none, without falling back to `.TextGrid`).
The file with the audio's stem and extension `.TextGrid` (any case) in the same
directory as the resolved audio; in a pool, the candidates are pool paths
named `<stem>.TextGrid` (any case) scored against the audio's
resolved path, where the score is 1 + the number of trailing *directory*
segments that are equal (case-insensitively) — the same directory scores
highest. A tie, or no candidate → none (not an error). With filesystem
access, the audio's own directory is listed for `<stem>.TextGrid` (any case).
For a URL, the companion is `<stem>.mzd`, else `<stem>.TextGrid` (that
exact case) beside it, the first that can be fetched; failed fetches mean
none.
The stem is the basename without its last extension.

## 6. Opening a row

- Window: `[start − padding, end + padding]` when start and end are known,
  else `[time − padding, time + padding]`; widened symmetrically to
  `min_window_s` if narrower; then shifted (not shrunk) to fit inside
  `[0, duration]`, and clipped only if the recording is shorter.
- Cursor at `review_time` if set, else `time` if known, else `start`. The
  window is always the row's own (from `time` / `start` / `end`).
- Selection `[start, end]` if known; otherwise none.
- Consecutive rows on the same recording only move the view (no reload).
- Values shown "at the row" are taken at the cursor time: the
  **measurement time**.
- Set time (key `T`): `review_time` := the current cursor position;
  clearing it returns to the row's own time.

## 7. Flags, comment, output

- Flags: `""` (unreviewed), `ok`, `bad`, `unsure`. Pressing a flag's key sets
  it; pressing the key of the flag already set clears it.
- Comment: free text, one line (newlines are replaced by spaces on write).
- Output: the input table, same delimiter, same column order, with
  `review_flag`/`review_comment` filled in (appended if they were absent).
  The table's comment lines (§1) come first, unchanged, each ending in `\n`.
  A cell is quoted when it contains the delimiter, `"`, `\r` or `\n`, or
  starts or ends with whitespace (`"` doubled). Line end `\n`; no BOM.
- `review_flag`: the row's flag; a row with no flag keeps a cell that holds
  some other non-empty value (one the spec doesn't know, e.g. `good`).
- `review_time`: written in place if the column exists; otherwise appended
  after `review_comment` only when some row has one. A row's cell is its
  `review_time` with 4 decimals, empty when cleared; rows whose review does
  not carry a time keep the cell as it was.
- `review_start` / `review_end` (§10): each written in place if the column
  exists; otherwise both appended (after `review_time` when that is
  appended) only when some row's bounds moved. A row whose bounds moved
  gets them with `boundaries.decimals` (6) decimals; the other rows keep
  their cells.
- **Ozen's values** (optional). When enabled, a row records, once it is
  open and its analysis covers the measurement time, `time` (the
  measurement time) and the value of every column of the visible overlays
  (the same columns, nearest frame and rounding as a data point; a frame
  more than 20 ms away counts as no analysis yet). These are written to
  `ozen_<name>` (`ozen_time`, `ozen_F1`, `ozen_Pitch`, ...): `time` with 4
  decimals, values with the registry's decimals, missing values empty.
  The columns are the union over all rows, `time` first and then registry
  order; each is written in place if a column with its key exists,
  otherwise appended after the review columns. Rows that recorded nothing
  keep their cells (empty when appended), and so does a record with no
  values. A missing value is written empty. Re-measuring a row (moving its
  time, changing the analysis) replaces its record.
- Desktop writes a sidecar `<table stem>.review.<ext>` next to the input
  (never overwrites the input); the web autosaves to browser storage keyed by
  a hash of the input text and offers the file as a download.

## 8. Opening a folder

The user may pick one folder holding the table and its recordings. Input:
the folder's files as `/`-separated paths relative to the folder (a web
folder pick drops the folder's own first segment). Every file in the folder
is then in the pool (§5), and the table's location is the folder.

The table is one of the **candidates**: files at the top of the folder (no
`/` in the path) whose name does not start with `.` and ends in `.csv` or
`.tsv` (any case). A file `<stem>.review.<ext>` is not a candidate when
`<stem>.<ext>` (any case) is one: it is that table's earlier review (§7),
offered for resuming as when the table is opened by itself.

1. Exactly one candidate is named `review.csv` or `review.tsv` (any case)
   → that one.
2. Otherwise, exactly one candidate → that one.
3. Otherwise, several → the user chooses; they are listed sorted by name,
   case-insensitively (ties by the name itself).
4. None → the folder is rejected (`no_table`).

## 9. Keys (review mode only; never while a text field has focus)

`review.json` `keys` and `flags[].key`: next row PageDown / `]`, previous
row PageUp / `[`, flags O / B / U, C focuses the comment, T sets the
measurement time to the cursor, S / E move the row's interval's start / end
boundary to the cursor (§10).

## 10. Boundaries (v2)

**The row's interval.** A valid row with start, end and a non-empty `tier`
names an interval of the TextGrid that its recording opens with. The tier
is the first whose name equals `tier` exactly, else the only one equal
ignoring case. The interval is the one of that tier (an interval tier) whose
start and end are both within `boundaries.tolerance_s` (1 ms) of the row's
reviewed bounds if it has them, else its start and end; among several, the
closest (the larger of the two differences, then the first). None → the row
opens as usual, with a note that its interval was not found.

**Boundaries.** On an interval tier of n intervals, boundary k (1 ≤ k < n)
is the time between intervals k-1 and k; the tier's outer edges are not
boundaries and never move. On a point tier, each point is a boundary.

**Linked boundaries.** The boundaries linked to boundary b are b itself
and, on every other tier, the boundary within `tolerance_s` of b's time
(the closest, if several; at most one per tier). With linking on (the
default; the user can turn it off), moving a boundary moves all of its
linked boundaries to the same time: a word's end and its last phone's end,
an utterance's start and its first word's start. The set is fixed when the
move starts (a drag does not pick up boundaries it passes). A move is
refused when the new time would reach or pass a neighbouring boundary or
an outer edge on any of the moving tiers: intervals never shrink to nothing
or change order. Boundaries are moved, not added or removed, by review;
the user may still add or remove boundaries with the normal editor, which
does not change any row's bounds.

**Rows follow moves.** When boundaries move from time a to time b on a set
of tiers, every row of that recording whose tier (resolved as above) is
one of them and whose current interval has an end within `tolerance_s` of
a gets that end set to b (start and end independently). So the next word's
start follows the previous word's end. These rows' bounds are then
**moved**, and written to `review_start` / `review_end` (§7). Undoing (or
redoing) a move brings the rows' bounds back (or forward) with the tiers.

**Edited TextGrids.** A recording whose tiers changed during the review
(by any edit) keeps its edited tiers: going back to one of its rows
reopens them, not the file. They are a second output, written as Praat
TextGrids (long format) with all tiers: on desktop a sidecar
`<TextGrid stem>.review.TextGrid` next to the TextGrid (or the audio, when
it had none; never overwriting the input); on the web a download (one file
as `<name>.TextGrid`, several as a zip that keeps their relative paths).
Edits are saved with the review (§7) and resume with it.

`review_cases.json` `boundaries` tests finding tiers and intervals, linked
boundaries, moves and rows following them, on its `tiers` (each interval
`[start, end, text]`; a point tier's points have start = end).

## 11. Handoff from another page (web only)

`?review=handoff`: a page (any origin) opens Ozen with `window.open` and
hands over the table and files by `postMessage`, as if the user had picked
a folder (§8). Only messages whose `source` is `window.opener` count, and
only the first valid handoff; Ozen shows the sender's origin.

1. Ozen → opener: `{type: "ozen-review-ready", version: 1}` (target `*`,
   no data), every second until the files arrive, for up to 60 s.
2. opener → Ozen: `{type: "ozen-review-handoff", version: 1, mode?,
   table?: {name, text}, files: [{path, blob}]}` — `blob` a Blob or File
   (or `data`, an ArrayBuffer, which may be transferred); `path` relative
   and `/`-separated (the §8 paths; `..` is refused). Without `table`, the
   table is picked from the files by §8. `mode` is `"review"` (the default
   when absent) or `"view"`; any other value is answered `bad_message`.
   With `"view"`, Ozen opens one recording and its TextGrid from `files`
   as if the user had opened them: no review, no review panel. The table,
   if sent, only picks them (its first row's audio and TextGrid cells);
   otherwise the only recording among the files, with its companion
   (§5: `.mzd`, else `.TextGrid`), else the only `.mzd`, else the only
   TextGrid. A view with an empty `files` list is malformed (`bad_message`).
3. Ozen → opener (to the sender's origin): `{type:
   "ozen-review-accepted", version: 1, rows}`, or `{type:
   "ozen-review-error", version: 1, code, message}` with `code` one of
   `bad_message`, `no_table`, `parse`, `choose_table` (several tables: the
   user picks one; not fatal), `no_audio` (view: no recording among the
   files, or several and no table row naming one). A view answers `rows: 0`.
4. **Send back** (the user's button), Ozen → opener (to the sender's
   origin): `{type: "ozen-review-result", version: 1, table: {name, text},
   textgrids: [{path, text}]}` — the reviewed table (§7) and the edited
   TextGrids, each at the path of the TextGrid it came from (or the audio's
   path with `.TextGrid` when it had none; an edited `.mzd` goes at its own
   `.mzd` path, §12). After a view, `table` is `null` and `textgrids` holds
   the one TextGrid (or `.mzd` document) as it is in the editor.

## 12. Annotation documents (`.mzd`)

An annotation document (`.mzd`, `format: "<name>-doc/1"`, e.g.
`aligner-doc/1`: utterances holding words holding phones, with who set each
time; the editing rules `EDITING.md` of its MIT core, which
both Ozens vendor) may stand wherever this spec reads a TextGrid: the
`textgrid` column, the companion (§5), a handed-over file (§11). It is
recognised by its extension `.mzd`, or by its content (gzip, or text
starting `format: "<name>-doc/`). The editor then shows the document's
tiers (the core's `toTiers`: `words`, one utterance tier per speaker,
`phones`), and every edit goes through the core's `applyEdit` (a refused
edit changes nothing and says why). Rows name these tiers in `tier` (§10)
like a TextGrid's.

An edited document is kept and written as a document, never as a TextGrid:
at the path of the `.mzd` it came from, in the same places an edited
TextGrid goes (§10: a sidecar on desktop, `<stem>.review.mzd`; the export
and Send back on the web, whose `textgrids` list then holds `.mzd` paths
with the document's text).
