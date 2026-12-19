# Review messages without pasting them into chat

1. Ask your assistant to prepare a private review sheet for a local input file and tell you the category names. Knack returns a review ID and a `Knack Results/review-<ID>.csv` file inside the approved workspace.
2. Open that file locally. Read each `message` and type an exact category name in its `decision` cell. Leave a cell blank to skip that row. `current_label` shows a label already on file, if any; it does not count as a new decision. To confirm it, type the same category in `decision` yourself.
3. Save in place as a comma-separated UTF-8 CSV, not as a workbook. Keep all rows and the original headers. You can sort whole rows, but do not change the `row`, `message`, `current_label`, or `review_id` cells. If a spreadsheet reformats those cells, reopen a fresh sheet and use a local text/CSV editor instead.
4. Ask your assistant: “Import my completed review `<ID>`.” Share only the ID, not the file, messages, or choices. Knack validates the whole sheet before recording any decisions. The source file stays unchanged. The result contains preview counts, not message text or individual choices.

If the input changed or a row with a filled decision was confirmed after the sheet was made, prepare a fresh sheet. To add decisions to another set of rows on the same sheet, clear the previously imported decisions from the sheet first; clearing those cells does not undo any recorded decisions. Avoid editing the input or importing and confirming decisions at the same time.

If you prefer, you can still tell the assistant the row numbers and your choices using the existing confirmation workflow. Previously generated sheets without a `decision` column still work for that workflow, but cannot be imported.
