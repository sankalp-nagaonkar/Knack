# Give Knack one job

## Try the saved sample first

Open a trusted `Try-Knack.html` from the [demo build](setup.md#build-from-source) in a recent browser. It already contains the trained sample model. Click **Try 12 examples** → **Sort messages** → **Flagged only**. Choose a category for a flagged row. **Save CSV** includes all rows and keeps your choices separate from the model's suggestions. No signup, installation, training or connection needed. It's an example of what you take away, not a way to train on new data.

## A first conversation

Use a connected assistant and a new, empty folder. The quotes below are prompts, not a recorded conversation.

> Try Knack with the public example. I want a little model that sorts card questions into Delivery, PIN and Refund. Tell me where it made mistakes.

The assistant should use **try_knack** once. No personal files are needed. Knack trains two small models by default, compares them on 87 validation messages and tests one on a different 87. The selected 10,977-byte model guessed PIN for one refund message. That message was flagged for a person. The separate 12-message example inbox includes deliberately ambiguous messages. Six need review; those twelve are not part of the score.

The first demo makes `card-mail` available by name. If that name already exists, the trial sorts the sample with its own new version and leaves your default alone. Keep that version ID to try the same demo again.

Close the chat, then in a fresh conversation ask:

> Find my saved card-mail model. Use it on demo:inbox without training again. Where is the file?

Look in **Knack Results**. Both CSVs should be present with different names. The model version should be unchanged. Try a new text file in the same folder, one message per line:

> Use card-mail on next-week.txt. Don't show any of the messages here. How many should I check?

The tool handles the whole batch at once. In the CSV, **review** means don't act on the suggestion without reading the message. Even a confident suggestion can be wrong on a different topic.

## Your own history

Copy only an approved export into your dedicated folder. A familiar header such as `message,category` works. For a store the columns might be `product_title,department`; tell the assistant those names. [File formats and limits](files.md)

> I repeatedly route store products. Preview catalog.csv using product_title as the text and department as the label. The departments were chosen by our team. Can you learn from them?

After checking that the categories make sense, ask to train a model called **store**. Explain which mistakes would matter. The assistant should use **fit_and_evaluate**. The task description is a note about the decision; the examples, not the note, determine what is learned. The default quality goal is 0.80 macro F1, which gives each category equal importance. One strong category can't make up for every weak one. Check the report before using the model.

## Starting without a dataset

> I need to spot urgent complaints, but I have no examples. Can you find a dataset? Show me what each label means before doing anything online.

Knack can [suggest public sources](datasets.md) from an offline list. The list doesn't currently measure complaint urgency. A negative review isn't necessarily urgent. Ask what makes a complaint urgent, then look for decisions made using that rule or collect some real examples. Don't substitute a sentiment score.

## Starting without labels

> I have feedback.txt. I want to separate approvals, questions and edit requests. Make me a private review sheet for 12 examples.

1. The assistant uses **prepare_review**. Open the named CSV locally. The first column identifies the original record, not its position on the sheet. The sample mixes random rows and rows with unclear category-word matches. This is a sampling heuristic, not a pretrained classifier.
2. Fill only the **decision** cells and save as CSV in place. Leave uncertain rows blank. Ask the assistant to **import_review** by ID. You don't have to share your answers with the chat. See [spreadsheet instructions](review.md).
3. Ask for more examples from the **same review scope**. Keep the original file and column selectors unchanged. A different question needs a new scope. If the file was already labeled, you can check a sample of those labels.
4. Once there are at least ten distinct examples in every intended category, confirm the scope and ask to train using those decisions. Ask to see the mistakes. Ten is only a floor. More representative decisions give better evidence. A representative **Other** category needs its own real labels. Don't assume review catches all unknown topics.

No file at all? Ask to start a named lesson with **add_examples**. Give real text and the category you actually assigned. Do this only with information you can share with the chat provider. Use the returned `lesson:name` in place of a file. Knack won't generate the ground truth.

## Take the model with you

Open the version folder named in the training result. For a compact text sorter, double-click **Sort.html**. Paste one message per line or open a UTF-8 text file. Check the flagged ones and save your CSV before changing the batch or closing the tab. See [browser limits](browser-predict.md). A high score alone doesn't mean a message was automatically sorted: unfamiliar words or weak evidence can also [trigger review](learning.md#predict-offline-in-another-process).

Keep `report.json` for provenance. To test the model with new labels, ask for a [fresh assessment](assessment.md). On another computer with Python, the following command from that folder reads only the saved weights and the runner:

```sh
python3.12 -I -S predict.py model.json "How do I change my PIN?"
```

The response contains a suggested label, a model score and a review flag. This is real local inference. No assistant, model service, installation of Knack, API key or network is required. The score isn't a calibrated probability. Never run code from an untrusted model folder.
