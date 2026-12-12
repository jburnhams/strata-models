Read any handwritten text, captions, or ink date/lab stamps on the back of this scanned photograph.

Rules:
- IGNORE printed paper manufacturer watermarks and backing logos (e.g. "KODAK", "THIS PAPER MANUFACTURED BY KODAK", "FUJICOLOR paper", "Agfa", "Ilford").
- Handwriting may be rotated or upside-down; read it carefully regardless of orientation.
- NEVER guess, infer, or invent any information that is not explicitly written on the back. Leave unknown fields `null` (or `[]` for `people`).
- `date`: nested object `{"year", "quarter", "season", "month", "day", "raw"}` — always emit the `date` object with all six keys (each `null` when no date is written):
  - `year`: 4-digit integer in `1800..2100` if written (expand 2-digit years like `'88` or `89` only when clearly a 20th-century print date; otherwise `null`).
  - `month`: integer `1..12` ONLY if a month is explicitly written; else `null`.
  - `day`: integer `1..31` ONLY if a day of the month is explicitly written; else `null`.
  - `quarter`: integer `1..4` ONLY if explicitly written (e.g. `Q3`) or directly implied by an explicitly written `month` (`1-3` -> `1`, `4-6` -> `2`, `7-9` -> `3`, `10-12` -> `4`); else `null`.
  - `season`: `"spring"`, `"summer"`, `"autumn"`, or `"winter"` ONLY if explicitly written (or an unambiguous seasonal holiday like Christmas -> `"winter"`) or directly implied by an explicitly written `month` (`3-5` -> `"spring"`, `6-8` -> `"summer"`, `9-11` -> `"autumn"`, `12`/`1`/`2` -> `"winter"`); else `null`.
  - `raw`: exact date phrase as written, or `null` if no date is written.
- `transcription`: exact verbatim transcription of all handwritten text (lines separated by `\n`), or `""` if blank.
- `people`: list of people's names or family labels explicitly mentioned, or `[]`.
- `location`: place or location explicitly mentioned, or `null`.
- `notes`: any other detail, event, occasion, age, or context written (not already captured by date/location/people), or `null`.
- Return ONLY JSON matching the schema.
