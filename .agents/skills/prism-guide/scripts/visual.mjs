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
    await page.close();
  }
  writeFileSync(
    join(out, "report.json"),
    JSON.stringify({ url, browser: browser.version(), report }, null, 2),
  );
} finally {
  await browser.close();
}
