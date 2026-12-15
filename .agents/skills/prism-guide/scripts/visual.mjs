// Dependencies resolve from the scratch directory so the skill stays dependency-free for rendering.
import { createRequire } from "node:module";
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { resolve, join } from "node:path";
import { pathToFileURL } from "node:url";
const require = createRequire(resolve("package.json"));
const { chromium } = require("playwright");
const { PNG } = require("pngjs");
const [source, out, baseline, limit] = process.argv.slice(2);
const live = source === "prism";
if (
  !out ||
  (limit !== undefined &&
    (!baseline || !Number.isFinite(+limit) || +limit < 0 || +limit > 255))
)
  throw Error(
    "visual.mjs prism|guide.html fresh-directory [baseline-directory [max-RGB-MAE]]",
  );
mkdirSync(out);
const url = live
  ? "https://axel-labs.com/prism/app.html"
  : pathToFileURL(resolve(source)).href;
const browser = await chromium.launch({
  executablePath: process.env.CHROMIUM_PATH,
  args: live ? [] : ["--disable-gpu", "--num-raster-threads=1"],
});
const report = [];
try {
  for (const [width, height] of [
    [1280, 800],
    [390, 844],
  ]) {
    const page = await browser.newPage({
      viewport: { width, height },
      deviceScaleFactor: 1,
      reducedMotion: "reduce",
    });
    const errors = [];
    page.on("pageerror", (e) => errors.push(e.message));
    await page.goto(url, { waitUntil: "load" });
    const selector = live ? "button[data-view]" : "nav button";
    const tabs = page.locator(selector);
    await tabs.first().waitFor();
    if ((await tabs.count()) !== 4) throw Error("Expected four tabs");
    await page.evaluate(() => document.fonts.ready);
    const inference =
      !live &&
      (await page.evaluate(
        () =>
          !!JSON.parse(document.querySelector("#guide-data").textContent)
            .inference,
      ));
    if (inference && (await page.evaluate(() => !!data.inference.moka))) {
      await page.waitForSelector("#board button.top", { timeout: 5000 });
    } else {
      if (inference) await page.waitForSelector("#features i", { timeout: 5000 });
    }
    if (live) {
      await page.waitForTimeout(1200);
      const pause = page.getByRole("button", { name: /^pause/i });
      if ((await pause.count()) === 1) await pause.click();
    }
    for (let i = 0; i < 4; i++) {
      const tab = tabs.nth(i);
      await tab.click();
      await page.mouse.move(0, 0);
      await page.evaluate(
        () =>
          new Promise((resolve) =>
            requestAnimationFrame(() => requestAnimationFrame(() => resolve())),
          ),
      );
      await page.waitForFunction(
        ([selector, i, attr]) =>
          document.querySelectorAll(selector)[i].getAttribute(attr) === "true",
        [selector, i, live ? "aria-current" : "aria-pressed"],
      );
      if (live) await page.waitForTimeout(900);
      await page.evaluate(() => window.scrollTo(0, 0));
      if (
        await page.evaluate(
          () => document.documentElement.scrollWidth > innerWidth,
        )
      )
        throw Error("Horizontal overflow");
      const name = width + "-" + i + ".png";
      const bytes = await page.screenshot({
        path: join(out, name),
        animations: "disabled",
      });
      if (errors.length) throw Error(errors.join("\n"));
      const row = { name, tab: await tab.innerText() };
      if (baseline) {
        const a = PNG.sync.read(readFileSync(join(baseline, name))),
          b = PNG.sync.read(bytes);
        if (
          a.width !== width ||
          a.height !== height ||
          b.width !== width ||
          b.height !== height
        )
          throw Error("Viewport mismatch");
        const diff = new PNG({ width, height });
        let sum = 0,
          changed = 0;
        for (let j = 0; j < a.data.length; j += 4) {
          let delta = 0;
          for (let c = j; c < j + 3; c++) {
            const d = Math.abs(a.data[c] - b.data[c]);
            delta += d;
            diff.data[c] = Math.min(255, d * 4);
          }
          diff.data[j + 3] = 255;
          sum += delta;
          if (delta) changed++;
        }
        row.mae = sum / (width * height * 3);
        row.changedPixels = changed;
        row.diagramOverlap = diagramOverlap(a, b);
        writeFileSync(join(out, "diff-" + name), PNG.sync.write(diff));
        if (limit !== undefined && row.mae > +limit) process.exitCode = 1;
      }
      report.push(row);
      console.log(
        name,
        row.tab,
        row.mae ?? "captured",
        row.changedPixels ?? "",
      );
    }
    if (!live) await checkPlayback(page, tabs, width);
    if (inference) await checkInference(page);
    if (errors.length) throw Error(errors.join("\n"));
    await page.close();
  }
  writeFileSync(
    join(out, "report.json"),
    JSON.stringify({ url, browser: browser.version(), report }, null, 2),
  );
} finally {
  await browser.close();
}
// Compare luminous structure at a coarser scale than individual animated fibers.
// Fixed crops exclude headings, controls and inspector at our two viewport sizes.
function diagramOverlap(a, b) {
  const [left, top, right, bottom, tile] =
    a.width === 1280 ? [12, 218, 912, 578, 20] : [10, 275, 380, 525, 10];
  let intersection = 0,
    union = 0;
  for (let y = top; y < bottom; y += tile)
    for (let x = left; x < right; x += tile) {
      const energy = ({ data, width }) => {
        let sum = 0;
        for (let j = y; j < y + tile; j++)
          for (let i = x; i < x + tile; i++) {
            const p = 4 * (j * width + i);
            // Discard the dim floor grid and the background gradient.
            sum += Math.max(0, (data[p] + data[p + 1] + data[p + 2]) / 3 - 36);
          }
        return sum;
      };
      const u = energy(a),
        v = energy(b);
      intersection += Math.min(u, v);
      union += Math.max(u, v);
    }
  if (!union) throw Error("Empty diagram comparison");
  return intersection / union;
}

// A still image can match perfectly even when playback is broken. Sample the
// rendered scene away from text and controls before the selected step changes.
async function checkPlayback(page, tabs, width) {
  const clip =
    width === 1280
      ? { x: 18, y: 255, width: 880, height: 295 }
      : { x: 15, y: 308, width: 360, height: 170 };
  const sample = async () => {
    const a = PNG.sync.read(await page.screenshot({ clip }));
    await page.waitForTimeout(280);
    const b = PNG.sync.read(await page.screenshot({ clip }));
    let pixels = 0;
    for (let j = 0; j < a.data.length; j += 4) {
      if (
        Math.abs(a.data[j] - b.data[j]) +
          Math.abs(a.data[j + 1] - b.data[j + 1]) +
          Math.abs(a.data[j + 2] - b.data[j + 2]) >
        60
      )
        pixels++;
    }
    return pixels;
  };
  await tabs.first().click();
  if (await sample()) throw Error("Motion during reduced-motion startup");
  await page.emulateMedia({ reducedMotion: "no-preference" });
  await page.reload();
  await page.evaluate(() => document.fonts.ready);
  const play = page.locator("#play");
  // Exercise navigation without pulses, so playback cannot mask a hard cut.
  await play.click();
  const settled = () =>
    page.waitForFunction(
      () =>
        document.querySelectorAll("article canvas").length === 2 &&
        !document.getAnimations().length,
      null,
      { timeout: 4000 },
    );
  for (const i of [1, 0, 2, 3, 0]) {
    await tabs.nth(i).click();
    await page.mouse.move(0, 0);
    const moving = await sample();
    await settled();
    if (moving < 40 || (await sample()))
      throw Error("Missing or unsettled tab transition to " + i);
    console.log(width, "transition to", i, moving, "moving pixels");
  }
  await tabs.evaluateAll((buttons) => {
    for (const i of [2, 1, 3, 0]) buttons[i].click();
  });
  await settled();
  if ((await tabs.first().getAttribute("aria-pressed")) !== "true")
    throw Error("Interrupted navigation lost the last selection");
  await play.click();

  for (let i = 0; i < 4; i++) {
    await tabs.nth(i).click();
    await page.mouse.move(0, 0);
    await settled();
    const step = await page.locator("footer input").inputValue();
    const pixels = await sample();
    if (
      pixels < 40 ||
      step !== (await page.locator("footer input").inputValue())
    )
      throw Error("Missing within-step animation on tab " + i);
    await play.click();
    await page.mouse.move(0, 0);
    if (await sample()) throw Error("Motion after pause on tab " + i);
    await play.click();
    if ((await sample()) < 40) throw Error("Resume failed on tab " + i);
    console.log(width, "tab", i, "moving pixels", pixels, "pause/resume OK");
  }
  await page.emulateMedia({ reducedMotion: "reduce" });
  await page.waitForFunction(
    () => document.querySelector("#play").ariaLabel === "Play",
    null,
    { timeout: 3000 },
  );
  await tabs.first().click();
  if (await sample()) throw Error("Motion after enabling reduced motion");
}

async function checkInference(page) {
  await page.click("#jump");
  if (await page.locator("#models").isVisible()) {
    const board = page.locator("#board button"),
      center = board.nth(40);
    const value = () => page.locator("#value").textContent();
    if (
      (await board.count()) !== 81 ||
      (await value()) !== "Value -0.229" ||
      (await center.getAttribute("title")) !== "E5 · 1.559"
    )
      throw Error("Moka opening mismatch");
    await center.click();
    if (!(await center.isDisabled()) || (await value()) !== "Value -0.201")
      throw Error("Moka move mismatch");
    await page.click("#wordsMode");
    await page.click("#goMode");
    if (!(await center.isDisabled())) throw Error("Lost position on switch");
    await page.click("#best");
    if ((await page.locator("#board .stone").count()) !== 2)
      throw Error("Top move failed");
    await page.click("#pass");
    await page.click("#pass");
    if (
      !(await page.locator("#best").isDisabled()) ||
      (await page.locator("#ranks button").count())
    )
      throw Error("Game did not end");
    await page.click("#restart");
    if ((await value()) !== "Value -0.229" || (await center.isDisabled()))
      throw Error("Moka reset failed");
    await page.click("#wordsMode");
    console.log("Moka opening, move, switch, policy, passes and reset passed");
  }
  const prompt = page.locator("#prompt");
  const words = await page.evaluate(() =>
    JSON.parse(document.querySelector("#guide-data").textContent)
      .inference.corpus.toLowerCase()
      .match(/[\p{L}\p{N}_]+/gu),
  );
  const counts = new Map();
  for (const w of words) counts.set(w, (counts.get(w) || 0) + 1);
  const long = words.find(
    (w, i) => counts.get(w) === 1 && Array.from(words[i + 1] || "").length > 3,
  );
  const word = long ?? words[0];
  await prompt.fill(word);
  const first = page.locator("#candidates button").first();
  const next = await first.locator("span").textContent();
  const ok = await page.evaluate(
    ([word, next]) => {
      const words = JSON.parse(
        document.querySelector("#guide-data").textContent,
      )
        .inference.corpus.toLowerCase()
        .match(/[\p{L}\p{N}_]+/gu);
      const successors = words.slice(1).filter((_, i) => words[i] === word);
      const expected =
        successors.filter((w) => w === next).length / successors.length;
      return (
        Math.abs(document.querySelector("#candidates meter").value - expected) <
          1e-6 &&
        document.querySelectorAll("#features i").length === 64 &&
        Number.isFinite(
          parseFloat(document.querySelector("#forecast").textContent),
        ) &&
        parseInt(document.querySelector("#budget").textContent) > 0
      );
    },
    [word, next],
  );
  if (!ok) throw Error("Invalid local prediction");
  await first.click();
  if ((await page.locator("#token").textContent()) !== next)
    throw Error("Candidate did not advance context");
  await prompt.fill(word);
  await page.selectOption("#cap", "3");
  if (
    long &&
    (parseInt(await page.locator("#budget").textContent()) !== 0 ||
      !(await first.isDisabled()))
  )
    throw Error("Length rule did not prune the sole successor");
  await prompt.fill("unknownwordfixturexyz");
  if (
    (await page.locator("#candidates button").count()) ||
    parseInt(await page.locator("#budget").textContent()) !== 0
  )
    throw Error("Stale prediction for unknown word");
  await page.click("#replay");
  const initial = await page.locator("#context").textContent();
  await page.waitForFunction(
    (initial) => document.querySelector("#context").textContent !== initial,
    initial,
    { timeout: 5000 },
  );
  console.log(
    "Local WASM inference, candidate selection, unknown word and replay passed",
  );
}
