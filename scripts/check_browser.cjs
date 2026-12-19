/* Black-box QA of a trusted demo Sort.html. No browser connection to an AI service. */
"use strict";
const assert = require("node:assert/strict");
const fs = require("node:fs/promises");
const {pathToFileURL} = require("node:url");
const {resolve} = require("node:path");
const {chromium} = require("playwright-core");
const axe = require("axe-core");

async function check(page) {
  assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
  const issues = await page.evaluate(async () => (await axe.run()).violations.map(
    issue => [issue.id, issue.nodes.map(node => node.target)]));
  assert.deepEqual(issues, []);
}

async function run() {
  assert(process.argv[2], "Provide a trusted demo Sort.html");
  const url = pathToFileURL(resolve(process.argv[2])).href;
  const browser = await chromium.launch({channel:"chrome", headless:true,
    args:["--disable-background-networking"]});
  try {
    const ctx = await browser.newContext({offline:true, viewport:{width:1150,height:810}});
    const page = await ctx.newPage();
    page.setDefaultTimeout(5000);
    const errors = [];
    page.on("request", r => { if (r.url() !== url) errors.push(r.url()); });
    page.on("pageerror", e => errors.push(e.message));
    page.on("console", m => { if (m.type()==="error") errors.push(m.text()); });
    await page.goto(url);
    assert.match(await page.innerText("#quality"), /86 of 87/);
    await page.evaluate(axe.source);
    await check(page);
    await page.focus("#examples");
    await page.keyboard.press("Enter");
    await page.focus("#sort");
    await page.keyboard.press("Space");
    assert.equal(await page.locator("#rows tr").count(),12);
    assert.equal(await page.evaluate(()=> document.activeElement.id),"result-heading");
    await check(page);
    await page.check("#reviews");
    assert.equal(await page.locator("#rows tr").count(),6);
    await page.locator("select").first().selectOption("Refund");
    assert.match(await page.innerText("#totals"), /5 left/);
    await page.setViewportSize({width:320,height:740});
    await check(page);
    await page.click("#again");
    await page.click("#resume");
    assert.match(await page.innerText("#totals"), /5 left/);
    const download = async () => {
      const [file] = await Promise.all([page.waitForEvent("download"),page.click("#download")]);
      assert(file.suggestedFilename().endsWith("-results.csv"));
      return fs.readFile(await file.path(),"utf8");
    };
    const rows = (await download()).trim().split("\r\n");
    assert.equal(rows.length,13);
    assert.equal(rows.slice(1).filter(r => r.endsWith(',"Refund"')).length,1);
    await page.click("#again");
    await page.click("#clear");
    await check(page);
    await page.click("#sort");
    assert(await page.isVisible("#error"));
    await page.fill("#messages","line\n".repeat(501));
    assert.match(await page.innerText("#error"), /500/);
    await page.click("#clear");
    await page.setInputFiles("#file",{name:"mail.csv", mimeType:"text/csv",buffer:Buffer.from("one,two")});
    assert.match(await page.innerText("#error"), /\.txt file/);
    await page.setInputFiles("#file",{name:"bad.txt", mimeType:"text/plain",buffer:Buffer.from([0xff])});
    await page.waitForFunction(() => document.querySelector("#error").textContent.includes("plain UTF-8"));
    assert.equal(await page.inputValue("#messages"), "");
    await page.fill("#messages","X".repeat(16385));
    await page.click("#sort");
    assert.match(await page.innerText("#error"), /16,384/);
    await page.click("#clear");
    await page.setInputFiles("#file",{name:"mail.txt",mimeType:"text/plain",
      buffer:Buffer.from('How do I change my PIN?\n\n=1+2\n\u200b＠x\n</script><img src=x>\n日本語,"hi"')});
    await page.waitForFunction(() => document.querySelector("#count").textContent === "5 of 500");
    await page.click("#sort");
    assert.equal(await page.locator("img").count(),0);
    assert.equal(await page.locator("#rows tr").count(),5);
    await check(page);
    const csv = await download();
    for (const sample of ['"PIN"',"'=1+2","'\u200b＠x",'日本語,""hi""','</script><img src=x>']) {
      assert(csv.includes(sample));
    }
    await page.reload();
    assert.equal(await page.inputValue("#messages"),"");
    assert.deepEqual(errors, []);
    console.log("Passed: offline Chrome",browser.version(),"keyboard, 320px layout, axe, review, import, CSV, reload.");
  } finally {
    await browser.close();
  }
}

run().catch(err => { console.error(err); process.exitCode=1; });
