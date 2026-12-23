# aligner-doc (`.mzd`): editing

The edit API of the aligner-doc core (`web/lib/mzd/aligner-doc-core.mjs`,
`src/aligner/mzd_core.py`): a verbatim copy of the "Editing" section of
the aligner's `docs/aligner-doc.md` (the format's spec), kept identical by
`tests/test_mzd_core.py`. MIT-licensed, like the core (`LICENSE`).

## Editing

`applyEdit(doc, edit, session)` (JavaScript, `web/lib/mzd/aligner-doc-core.mjs`)
/ `apply_edit(doc, edit, session)` (Python, `src/aligner/mzd_core.py`) returns a
NEW document with one edit applied; `doc` itself is not changed. The result
always passes `validate`. A refused edit throws `AlignerDocError` (a JavaScript
`Error`, a Python `ValueError`) whose `code` says why (the table below). The
shared vectors `docs/mzd/vectors/edits.json` hold one case per rule: `{name,
before, edit, session, after, after_mzd}` (`after_mzd` = `dumps(after)`) or
`{..., error}` (the code); both twins pass every one with the same `dumps`
text.

### Paths, and the editor's tiers

An edit names its object by a `path` of indices into the document: `{u}` an
utterance (`utterances[u]`), `{u, w}` a word (`utterances[u].words[w]`), `{u,
w, p}` a phone (`.phones[p]`, i.e. slot `p`), `{u, n}` a nonspeech entry
(`utterances[u].nonspeech[n]`; only `move` and `ratify` take it). Indices are
integers; anything else, or an index out of range, is `bad_path`, and so is a
path of the wrong level for the edit.

`toTiers(doc)` / `to_tiers(doc)` gives an editor the same tiers as
`to_textgrid` (`words`, one utterance tier per speaker, `phones`; the utterance
tier(s) alone for a transcript) as `{tiers: [{name, kind, speaker?,
intervals}], untimed}`:

- `kind` is `"words"`, `"utterance"` or `"phones"`; an utterance tier has
  `speaker` when its utterances name one.
- `intervals` (`[[start, end, label, path]]`, in time order) cover the tier
  from 0 to `duration` (else to the document's last time), like a TextGrid
  tier: the timed objects (those with both a start and an end) and the gaps
  between them (label `""`). Each object carries the path that edits it (a
  filler on `phones`: `{u, n}`). A gap's path says where it lies: `{u}` inside
  a timed utterance (on the `words` tier: an utterance of the
  `aligned_speaker`, when the document names one), on the `phones` tier `{u,
  w}` inside a timed word, else `null` (on an utterance tier, a gap is always
  `null`). Gaps are cut at those edges, so one gap has one path: joining the
  adjacent gaps gives exactly the TextGrid's intervals.
- `untimed` (`[{path, label, start?, end?}]`, document order: a word, then its
  phones) lists the words and phones without a start or an end (deleted
  phones are not in it: `restore` places them), with the time each has.

Indices shift after an edit that adds or removes an utterance, word or phone:
read the tiers again.

### Edits

| `kind` | fields | |
|---|---|---|
| `move` | `targets` (`[{path, edge}]`, edge `"start"` / `"end"`), `time` | set one time on one or more objects at once (g) |
| `relabel` | `path` (a phone), `phone` | change a phone's symbol (a) |
| `delete` | `path` (a phone) | delete a phone (b) |
| `restore` | `path` (a phone), `start`, `end` | place a deleted phone again (b) |
| `insert` | `path` (`{u, w}`), `after` (a phone index, or -1 = before the first), `phone`, `start`, `end` | add a phone (c) |
| `word_text` | `path` (a word), `text` | change a word (d) |
| `word_add` | `path` (`{u}`), `word`, `start`, `end` | add a word (e) |
| `word_remove` | `path` (a word) | remove a word and its phones (e) |
| `word_split` | `path` (a word), `time`, `words` (`[left, right]`) | split a word in two (j) |
| `word_merge` | `path` (a word), `word` | join a word with the next one (j) |
| `utt_text` | `path` (`{u}`), `text` | change an utterance's text (f) |
| `utt_add` | `speaker` (optional), `start`, `end`, `text` | add an utterance (i) |
| `utt_remove` | `path` (`{u}`) | remove an utterance, its words and nonspeech (i) |
| `utt_split` | `path` (`{u}`), `time` | split an utterance in two (i) |
| `utt_merge` | `path` (`{u}`) | join an utterance with the speaker's next one (i) |
| `ratify` | `path` | a person checked the object's times (g) |
| `coalesce` | `path` (a phone), `with` (`"next"` / `"prev"`), `phone` (optional) | the slot is realised by its adjacent placed phone (k) |
| `uncoalesce` | `path` (a phone) | the slot is no longer realised by its neighbour (k) |

Times are seconds (numbers). A phone symbol is one non-empty symbol without
white space, never `_` or `sil`; a word likewise one non-empty word without
white space (the utterance text is free). A malformed edit (unknown `kind`, a
missing or mistyped field) is `bad_edit`.

**A time a person sets** (`move`, `restore`, `insert`, `word_add`,
`utt_add`, and the cut of `utt_split` / `word_split`) is
`given`: the edit writes `<edge>_by: "given"`, except when the object's own
source already says given (its `times`, else the document's `times`, else the
default: given), where it leaves `<edge>_by` out. So a transcript-level file
(`times: "given"`) stays free of `_by` keys, and an alignment (`times:
"aligned"`) marks every time a person set.

**Checks on a new time** (the same as the validator's, made explicit):
*inside*: within the parent's span, i.e. the parent's own start / end where it
has them, else its parent's (a phone in its word, a word or nonspeech entry in
its utterance, an utterance in `[0, duration]`), else `outside`; *no
overlap*: every time of a sibling before it is <= its start and every time of
a sibling after it is >= its end (siblings: the word's phones, the utterance's
words or nonspeech, the speaker's utterances; deleted phones and untimed
objects have no times and never collide), else `overlap`; `start < end`, else
`order`.

### The rules

a) **relabel** (`deleted` phone: `deleted`). A symbol that differs from the
   phone's slot symbol gets `by: "person"`; back to the slot's symbol, `by` is
   removed; an inserted phone (slot `_`) keeps or gets `by: "person"`. To the
   symbol the phone already has: nothing changes (the edit still counts in
   `edits`). A word without `pron` has no slots: the symbol changes, `by` is
   not touched.

b) **delete** (already deleted: `deleted`). The phone gets `deleted:
   "person"`; its `start`, `end`, `substates`, `start_by`, `end_by` go
   (everything else, `by` included, stays); its neighbours do not change.
   Deleting an inserted phone (slot `_`) removes the phone and its `_` slot
   (`slots` goes when no `_` is left). **restore** (not deleted:
   `not_deleted`), whatever the deletion's cause: `deleted` goes (and `into`
   with it), `start` / `end` are set as given times, inside the word,
   overlapping no placed phone.

c) **insert**. A `_` enters the slots at position `after + 1` (`slots`
   written out) and the phone `{phone, by: "person", start, end}` (given
   times) enters the phones there; its times lie inside the word and overlap no
   placed phone. A word with `pron` but no phones first gets one untimed phone
   per slot (one phone per slot), so `after` counts those. A word without
   `pron`: the phone is inserted, then the word is rebuilt from its phones as in
   (d) (`pron` = the phones, `by` cleared).

d) **word_text**. `word` = the text. `pron` = `[the non-deleted phones'
   symbols, in order, joined by spaces]` (no phones: `pron` goes);
   `pron_used`, `token`, `form_from`, `form_rules`, `form_source` and
   `other_forms` go; the slots become implicit: deleted phones are removed,
   `by` is cleared on every phone, `slots` goes. Times, `substates`, `flags`
   stay.

e) **word_add**: inside the utterance, overlapping no word (every time of a
   word before it <= its start, every time of a word after it >= its end),
   only under the `aligned_speaker`'s utterances when the document names one
   (else `speaker`); the word `{word, start, end}` (given times, no `pron`, no
   phones) enters the utterance's words at its time order (after the last word
   that ends by its start). **word_remove**: the word and its phones go (an
   utterance left without words keeps `words: []`).

f) **The utterance's text** is free-form. After `word_text`, `word_add` or
   `word_remove`: if the text equalled the OLD words' plain text joined by
   single spaces (each word's `word`, else its first form with `-`, the text
   `from_alignment_json` writes), it becomes the new words' plain text;
   otherwise it is untouched (the same after `word_split` and `word_merge`).
   `utt_text` sets the text and never touches the words.

g) **move** `{kind: "move", targets: [{path, edge}], time}` sets `time` as
   the `start` or `end` of every target (a given time each; the single
   `{path, edge}` form of the first edit API is gone: `bad_edit`). The targets
   are all set first and the document is checked once after, so one move can
   carry a shared boundary: the end of a word and of its last phone together
   with the start of the next word and of its first phone (moved one at a
   time, the first would cross the second, `overlap`, or leave its word,
   `outside`). An edge the object does not have yet (an untimed word, a phone
   of a partial alignment) is set the same way. Each moved object must then
   keep `start < end` (`order`), stay inside its parent (`outside`), not cross
   a placed sibling (`overlap`), and keep its timed children inside it
   (moving a word's start past its first phone alone: `children`; move both).
   The first target that fails, in the order given, names the error, and
   nothing is changed. A deleted phone has no times (`deleted`). **ratify** sets
   `start_by` / `end_by: "ratified"` on the object's times that are not
   already given (a given time stays given: it outranks a ratified one); an
   object without times is `untimed`, a deleted phone `deleted`.

h) **The session** `{who, tool, at}` (three strings, else `bad_session`): the
   document's top-level `edits` list holds `{who, tool, at, changes}` per run
   of edits. `applyEdit` adds 1 to `changes` of the LAST entry when its `who`
   and `tool` are the session's (its `at`, the run's start, stays); otherwise
   it appends `{who, tool, at, changes: 1}`. Objects carry no per-object
   `who`: the log says who edited the file, the `by` / `deleted: "person"` /
   `_by` marks say what a person decided.

i) **Utterances.** **utt_add** `{speaker, start, end, text}` adds the
   utterance `{speaker, text, start, end}` (given times, no words;
   `speaker` left out: an utterance without one) inside `[0, duration]`
   (`outside`), overlapping none of the same speaker's utterances (`overlap`);
   it enters the list after that speaker's utterances that end by its start
   and before the ones after it, and among the other speakers' by its start
   (before the first one that starts later). **utt_remove** removes the
   utterance with its words and nonspeech. **utt_split** `{path, time}`: the
   time lies strictly inside the utterance (its span, as for a child:
   `outside`); the utterance ends there and a new one of the same speaker
   (same `times`) starts there and keeps the old end. Its words follow by
   time: a word with a time before the split and one after it is refused
   (`splits_word`; split or move the word first); a word without times (or
   only at the split time) goes with the nearest word in order that lies on
   one side (a tie, or no such word: the first half). Nonspeech follows the same way;
   a silence or pause across the time is cut in two there (each piece keeps
   its kind, loses `substates`), a filler across it is `splits_word`. The text
   follows only when it spelled the words (rule f): each half gets its words'
   plain text; a text that does not spell the words (also: a text without
   words) cannot be split (`text_unsplittable`; set the texts with
   `utt_text`, or split the words first). An utterance without `text` stays
   without. **utt_merge** `{path}` joins the utterance with the next one of
   the same speaker in the list (none: `not_adjacent`; by the time order of a
   speaker's utterances nothing of that speaker lies between them; other
   speakers' utterances between them stay as they are): the text is the two
   plain texts joined by a space (when either has `text`), the words and
   nonspeech are concatenated, the end is the second's (with its source:
   `end_by` when that differs from the merged utterance's own), and the
   second utterance goes.

j) **Words.** **word_split** `{path, time, words: [left, right]}` (two
   words, as `word_text` takes them): the time lies strictly inside the word
   (`outside`); the word ends there as `left` and a word `right` starts there
   and keeps the old end. The phones follow by time: a phone across the time
   is refused (`splits_phone`); a phone without times (deleted, or not placed)
   goes with its nearest placed phone in slot order (a tie, or no placed phone
   at all: the left word). Each half is then rebuilt from its phones as in
   (d) (its `pron` = its non-deleted phones; so a deleted phone is dropped
   with the slots), keeping `times` and `flags`. **word_merge** `{path, word}`
   joins the word with the next word of the utterance (none: `not_adjacent`):
   `word` = the given word, the phones concatenated, the end the second's
   (with its source, as for utt_merge), `flags` the union, then rebuilt as in
   (d); the second word goes.

k) **Coalescence.** **coalesce** `{path, with, phone?}`: the slot at `path`
   (placed or deleted) is realised by the adjacent phone in direction `with`
   (`"next"` / `"prev"`, else `bad_edit`): the IMMEDIATELY adjacent phone in
   the utterance, across a word boundary too (the Rules of `into`: none, or a
   word without phones in between, `not_adjacent`), which must be placed
   (deleted: `deleted`). The slot gets `deleted: "person"` (a person decided,
   whatever the cause was), loses `start`, `end`, `substates`, `start_by`,
   `end_by` (as delete), and gets `into: with`; an existing `into` is replaced.
   An inserted phone (slot `_`) has no slot to keep (`inserted`; delete it). When
   the slot was placed, the target takes over its freed span: the target's edge
   facing the slot goes to the slot's far edge (given; any gap between them is
   covered too). Across a word boundary the words' shared edge moves with it
   (the slot's word ends, or starts, where the target now begins, or ends); a
   word left with no span loses its `start` / `end` (untimed). The usual move
   checks apply (`order`, `outside`, `overlap`), and a target that would cover
   a nonspeech entry (a pause, a filler) is `overlap`. With `phone`, the
   target is relabelled as by relabel (a): `by: "person"` when it differs from
   its slot, no `by` when it is the slot's symbol again. **uncoalesce**
   `{path}`: `into` goes; the slot stays deleted with its cause (placing it
   again is `restore`). A phone that is not deleted: `not_deleted`; a deleted
   one without `into`: `not_coalesced`.

   **After every edit**, an `into` that no longer names the SAME placed phone
   it named before the edit goes; its slot stays deleted. That is: its target
   was deleted (delete, coalesce of the target itself) or removed (delete of an
   inserted phone, word_remove, utt_remove), a phone was inserted between them,
   or a split put them in different utterances (utt_split). Moving times,
   relabelling the target, ratify and text edits keep it. Rule (d) (word_text,
   word_split, word_merge, an insert into a word without `pron`) removes
   deleted phones, and their `into` with them.

### Error codes

| `code` | |
|---|---|
| `bad_path` | the path names no object, or one of the wrong level for this edit |
| `bad_edit` | an unknown `kind`, a missing or mistyped field, a bad phone symbol or word, `after` out of range |
| `bad_session` | the session is not `{who, tool, at}` (strings) |
| `order` | the new start is not before the end |
| `outside` | the new time(s) leave the parent's span; a split time not strictly inside the object |
| `overlap` | the new time(s) overlap or cross a placed sibling (for utt_add: an utterance of the same speaker) |
| `children` | a move would leave a timed child outside its parent |
| `deleted` | the phone is deleted (relabel, move, ratify), or already deleted (delete); coalesce into a deleted phone |
| `not_deleted` | restore or uncoalesce of a phone that is not deleted |
| `inserted` | coalesce of an inserted phone (slot `_`) |
| `not_coalesced` | uncoalesce of a deleted phone without `into` |
| `untimed` | ratify of an object without times |
| `speaker` | word_add under an utterance of a speaker other than `aligned_speaker` |
| `splits_word` | utt_split at a time inside a word (or a filler) of the utterance |
| `splits_phone` | word_split at a time inside a phone of the word |
| `text_unsplittable` | utt_split of an utterance whose text does not spell its words |
| `not_adjacent` | utt_merge / word_merge with no next utterance of the speaker / next word in the utterance; coalesce with no adjacent phone in the utterance |
| `invalid` | the result does not validate (an invalid input document) |

Reading and writing errors have `code` `"unreadable"` (not YAML / JSON / a
aligner-doc) or `"invalid"` (breaks the schema).
