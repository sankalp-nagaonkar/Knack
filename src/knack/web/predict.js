/* SPDX-License-Identifier: MIT */
"use strict";

function predict(model, text) {
  const invalidModel = "Invalid or unsupported model. Export a fresh Knack model and try again.";
  const isRecord = value => value !== null && typeof value === "object" && !Array.isArray(value);
  if (typeof text !== "string") throw new TypeError("Provide the message as text.");
  if (!isRecord(model) || !["format", "labels", "features", "bias", "weights"]
    .every(key => Object.hasOwn(model, key))) throw new TypeError(invalidModel);
  const {format, labels, features: mode, bias, weights} = model;
  const validVector = vector => Array.isArray(vector) && vector.length === labels.length &&
    vector.every(value => typeof value === "number" && value >= -1e6 && value <= 1e6);
  if (format !== "knack-text-v1" || !Array.isArray(labels) || labels.length < 2 ||
      labels.length > 100 || new Set(labels).size !== labels.length ||
      !labels.every(label => typeof label === "string" && /[^\p{White_Space}\u001c-\u001f]/u.test(label)) ||
      (mode !== "binary" && mode !== "ngrams") || !validVector(bias) || !isRecord(weights)) {
    throw new TypeError(invalidModel);
  }

  // Unicode 15.0 folds not handled by lowercasing NFKC text. Cherokee folds
  // to uppercase, and both forms of lowercase sigma fold to σ.
  const folds = {
    __proto__: null,
    "ß": "ss", "ǰ": "ǰ", "ͅ": "ι", "ΐ": "ΐ", "ΰ": "ΰ", "ς": "σ",
    "ᲀ": "в", "ᲁ": "д", "ᲂ": "о", "ᲃ": "с", "ᲄ": "т", "ᲅ": "т",
    "ᲆ": "ъ", "ᲇ": "ѣ", "ᲈ": "ꙋ", "ẖ": "ẖ", "ẗ": "ẗ", "ẘ": "ẘ",
    "ẙ": "ẙ", "ὐ": "ὐ", "ὒ": "ὒ", "ὔ": "ὔ", "ὖ": "ὖ", "ᾀ": "ἀι",
    "ᾁ": "ἁι", "ᾂ": "ἂι", "ᾃ": "ἃι", "ᾄ": "ἄι", "ᾅ": "ἅι", "ᾆ": "ἆι",
    "ᾇ": "ἇι", "ᾐ": "ἠι", "ᾑ": "ἡι", "ᾒ": "ἢι", "ᾓ": "ἣι", "ᾔ": "ἤι",
    "ᾕ": "ἥι", "ᾖ": "ἦι", "ᾗ": "ἧι", "ᾠ": "ὠι", "ᾡ": "ὡι", "ᾢ": "ὢι",
    "ᾣ": "ὣι", "ᾤ": "ὤι", "ᾥ": "ὥι", "ᾦ": "ὦι", "ᾧ": "ὧι", "ᾲ": "ὰι",
    "ᾳ": "αι", "ᾴ": "άι", "ᾶ": "ᾶ", "ᾷ": "ᾶι", "ῂ": "ὴι", "ῃ": "ηι",
    "ῄ": "ήι", "ῆ": "ῆ", "ῇ": "ῆι", "ῒ": "ῒ", "ῖ": "ῖ", "ῗ": "ῗ",
    "ῢ": "ῢ", "ῤ": "ῤ", "ῦ": "ῦ", "ῧ": "ῧ", "ῲ": "ὼι", "ῳ": "ωι",
    "ῴ": "ώι", "ῶ": "ῶ", "ῷ": "ῶι",
  };
  const folded = text.normalize("NFKC").toLowerCase()
    .replace(/[\u13F8-\u13FD\uAB70-\uABBF]/gu, char => char.toUpperCase())
    .replace(/[^\x00-\x7F]/gu, char => folds[char] ?? char);
  // Python's word runs (without underscore) are Unicode letters and numbers,
  // not combining marks. Do not normalize again after case folding.
  const tokens = folded.match(/[\p{L}\p{N}]+/gu) ?? [];
  const counts = new Map();
  const increment = term => counts.set(term, (counts.get(term) ?? 0) + 1);
  for (const token of tokens) {
    if (mode === "binary") counts.set(token, 1);
    else increment(token);
  }
  const words = counts.size;
  if (mode === "ngrams") {
    for (let i = 1; i < tokens.length; i++) increment(`${tokens[i - 1]} ${tokens[i]}`);
  }

  // Keep Python's feature insertion order and first-maximum tie break.
  const argmax = values => values.reduce((best, value, i) => value > values[best] ? i : best, 0);
  const evidence = labels.map(() => 0);
  const supported = new Set();
  let known = 0;
  for (const [term, count] of counts) {
    if (!Object.hasOwn(weights, term)) continue;
    const vector = weights[term];
    if (!validVector(vector)) throw new TypeError(invalidModel);
    if (!term.includes(" ")) known++;
    const leader = argmax(vector);
    let alternative = -Infinity;
    for (let i = 0; i < labels.length; i++) {
      if (i !== leader) alternative = Math.max(alternative, vector[i]);
      evidence[i] += vector[i] * count;
    }
    if (vector[leader] - alternative >= 1.6094379124341003) supported.add(leader); // ln(5)
  }

  const logits = bias.map((prior, i) => prior + evidence[i]);
  const best = argmax(logits);
  // Compensated summation, like Python 3.12's sum() on floats.
  let total = 0;
  let correction = 0;
  for (const logit of logits) {
    const shifted = Math.exp(logit - logits[best]);
    const next = total + shifted;
    correction += total >= shifted ? (total - next) + shifted : (shifted - next) + total;
    total = next;
  }
  const score = 1 / (total + correction);
  const review = !supported.has(best) || 2 * known < words || score < 0.70;
  return {label: labels[best], score, review};
}
