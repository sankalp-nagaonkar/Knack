/* SPDX-License-Identifier: MIT */
(() => {
  const byId = id => document.getElementById(id);
  const {name, model, split, test, examples} = JSON.parse(byId("sorter").textContent);
  const input = byId("messages"), file = byId("file"), filter = byId("reviews");
  const title = name.replaceAll(/[-_]/g, " ").replace(/^[a-z]/, letter => letter.toUpperCase());
  document.title = title + " · Knack";
  byId("title").textContent = title;
  byId("purpose").textContent = model.labels.length <= 5
    ? "Sort messages into " + new Intl.ListFormat("en", {type:"disjunction"}).format(model.labels) + "."
    : "Sort messages into " + model.labels.length + " categories.";
  byId("quality").textContent = test.correct + " of " + split.test + " first choices were right, including messages flagged for review.";
  for (const label of test.labels) {
    const row = document.createElement("div");
    const category = document.createElement("bdi"), ratio = document.createElement("span");
    category.textContent = label.name;
    ratio.textContent = label.correct + " of " + label.total;
    row.append(category, ratio);
    byId("breakdown").append(row);
  }
  const miss = test.mistakes[0];
  byId("mistake").textContent = miss
    ? "It mistook " + miss.count + " “" + miss.actual + "” " +
      (miss.count === 1 ? "message" : "messages") + " for “" + miss.predicted + "”."
    : "It made no mistakes on this test.";
  byId("split").textContent = "The model learned from " + split.train +
    " examples. Another " + split.validation + " were used to choose a model. The last " +
    split.test + " were kept separate for testing, including messages flagged for review.";
  byId("automatic").textContent = "Of the " + test.sorted +
    " messages not flagged for review, " + test.errors + " were wrong.";
  byId("credit").hidden = !examples.length;

  let results = [], lastInput = null;
  const lines = () => input.value.split(/\r\n?|\n/).filter(line => line.trim());
  function error(message) {
    byId("error").textContent = message;
    byId("error").hidden = !message;
    input.setAttribute("aria-invalid", String(Boolean(message)));
  }
  function changed() {
    error("");
    const many = input.value.length > 1000000;
    const n = many ? 0 : lines().length;
    byId("count").textContent = many ? "Over the size limit" : n ? n + " of 500" : "";
    byId("examples").hidden = !examples.length || Boolean(input.value);
    byId("clear").hidden = !input.value;
    byId("pick").textContent = input.value ? "Append a text file" : "Open a text file";
    byId("resume").hidden = lastInput !== input.value;
    if (many) error("Split this into batches of up to one million characters.");
    else if (n > 500) error("Use at most 500 messages at a time.");
  }
  function replace(text) {
    input.value = text;
    changed();
    input.focus();
  }
  byId("examples").onclick = () => replace(examples.join("\n"));
  byId("clear").onclick = () => {
    results = [];
    byId("rows").replaceChildren();
    lastInput = null;
    replace("");
  };
  input.oninput = changed;
  byId("pick").onclick = () => file.click();
  file.onchange = async () => {
    const source = file.files[0];
    file.value = "";
    if (!source) return;
    if (!/\.txt$/i.test(source.name) || source.size > 1000000) {
      error("Choose a UTF-8 .txt file up to 1 MB.");
      return;
    }
    const previous = input.value;
    try {
      const text = new TextDecoder("utf-8", {fatal:true}).decode(await source.arrayBuffer());
      if (text.includes("\0")) throw new TypeError();
      if (input.value !== previous || byId("start").hidden) return;
      replace((previous ? previous + "\n" : "") + text);
    } catch {
      error("Save the file as plain UTF-8 text and try again.");
    }
  };
  function updateSummary() {
    const flagged = results.filter(row => row.review).length;
    const checked = results.filter(row => row.review && row.choice).length;
    byId("totals").textContent = results.length + (results.length === 1 ? " message. " : " messages. ") +
      flagged + " flagged for review. " + (flagged ? (flagged - checked) + " left to check." : "");
    filter.disabled = !flagged;
    byId("none").hidden = Boolean(flagged);
  }
  function render() {
    const fragment = document.createDocumentFragment();
    results.forEach((row, index) => {
      if (filter.checked && !row.review) return;
      const tr = document.createElement("tr");
      const text = tr.insertCell(), suggestion = tr.insertCell(), choice = tr.insertCell();
      text.textContent = row.text;
      text.dir = "auto";
      suggestion.textContent = row.label;
      if (row.review) {
        const flag = document.createElement("strong");
        flag.textContent = "Review";
        suggestion.prepend(flag);
      }
      const select = document.createElement("select");
      select.setAttribute("aria-label", "Your choice for message " + (index + 1));
      select.add(new Option("Not checked", ""));
      for (const label of model.labels) select.add(new Option(label, label));
      select.value = row.choice;
      select.onchange = () => {
        row.choice = select.value;
        updateSummary();
      };
      choice.append(select);
      fragment.append(tr);
    });
    byId("rows").replaceChildren(fragment);
    updateSummary();
  }
  filter.onchange = render;
  function showResults() {
    byId("start").hidden = true;
    byId("results").hidden = false;
    filter.checked = false;
    render();
    byId("result-heading").focus();
  }
  byId("resume").onclick = showResults;
  byId("sort").onclick = () => {
    changed();
    if (!byId("error").hidden) return;
    const messages = lines();
    if (!messages.length) {
      error("Add a message first, or open a text file.");
      input.focus();
      return;
    }
    if (messages.some(line => [...line].length > 16384 || line.includes("\0"))) {
      error("Use plain text up to 16,384 characters per line.");
      return;
    }
    if (lastInput !== input.value) {
      try {
        results = messages.map(text => ({text, ...predict(model, text), choice:""}));
      } catch {
        error("This sorter couldn’t run. Open a fresh copy of your model.");
        return;
      }
      lastInput = input.value;
    }
    showResults();
  };
  byId("again").onclick = () => {
    byId("results").hidden = true;
    byId("start").hidden = false;
    changed();
    input.focus();
  };
  function cell(value) {
    let text = String(value);
    if (/^[\s\p{Cc}\p{Cf}]*[=+\-@＝＋－＠\t\r\n]/u.test(text)) text = "'" + text;
    return '"' + text.replaceAll('"', '""') + '"';
  }
  byId("download").onclick = () => {
    const records = [["row","message","action","suggested_category","score","decision"]];
    results.forEach((row, i) => records.push([i + 1, row.text, row.review ? "review" : "sorted",
      row.label, row.score.toFixed(5), row.choice]));
    const csv = records.map(row => row.map(cell).join(",")).join("\r\n") + "\r\n";
    const link = document.createElement("a");
    const url = URL.createObjectURL(new Blob(["\uFEFF", csv], {type:"text/csv;charset=utf-8"}));
    link.href = url;
    link.download = name + "-results.csv";
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 5000);
  };
  changed();
  byId("workspace").hidden = false;
})();
