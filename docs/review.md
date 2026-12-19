# Review messages without pasting them into chat

1. Ask your assistant to prepare a private review sheet for a local input file and tell you the category names. Knack returns a review ID, a decision group called `review_scope`, and a `Knack Results/review-<ID>.csv` file inside the approved workspace. Omit the scope to start a new decision. Use the returned scope for later rounds of the same decision.
2. Open that file locally. Read each `message` and type an exact category name in its `decision` cell. Leave a cell blank to skip that row. `current_label` shows a label already on file, if any; it does not count as a new decision. To confirm it, type the same category in `decision` yourself.
3. Save in place as a comma-separated UTF-8 CSV, not as a workbook. Keep all rows and the original headers. You can sort whole rows, but do not change the `row`, `message`, `current_label`, or `review_id` cells. If a spreadsheet reformats those cells, reopen a fresh sheet and use a local text/CSV editor instead.
4. Ask your assistant: “Import my completed review `<ID>`.” Share only the ID, not the file, messages, or choices. Knack validates the whole sheet before recording any decisions. The source file stays unchanged. The result contains preview counts, not message text or individual choices.

If the input changed or a row with a filled decision was confirmed after the sheet was made, prepare a fresh sheet. To add decisions to another set of rows on the same sheet, clear the previously imported decisions from the sheet first; clearing those cells does not undo any recorded decisions. Avoid editing the input or importing and confirming decisions at the same time.

If you prefer, tell the assistant row numbers and choices with `confirm_labels` only when you are comfortable sharing the choices in chat. Older unscoped sheets and logs aren't used: they can't prove which decision a label belongs to. Keep them for reference and prepare a fresh sheet.

## Reuse the right decisions

The **review ID** identifies one sheet. The **scope** links multiple sheets for the same decision. Reuse the same source, column arguments and scope for preview, training or assessment. Without a scope, Knack reads only the original file. A changed file, different selector or another scope won't pick up these decisions. Always start a new scope for a different question, even if both questions have the same possible answers.

For example, with Knack installed, `feedback.txt` in an approved `work` folder, and a new scope named `intent`:

```sh
knack --workspace work review feedback.txt Question Approval Edit --review-scope intent
# Fill the decision cells, save, then replace SHEET_ID with the returned review ID.
knack --workspace work import-review SHEET_ID
knack --workspace work preview feedback.txt --review-scope intent
knack --workspace work train feedback feedback.txt --task "Sort feedback" --review-scope intent
```

Repeat review and import until you have enough real examples. [Guided reviews](recipes.md#suggest-choices-without-training) use a saved question version as the scope; don't use suggestions as labels. These sheets are for **text**, not for verifying images. The CSV saved by the browser sorter is a results file, not a review sheet.
