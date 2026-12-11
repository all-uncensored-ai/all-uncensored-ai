// Renders the README diagrams to assets/diagram-<name>-<theme>.png at 2x.
// Usage: node scripts/diagrams/render.js [name ...]   (default: every diagram)
const path = require("path");
const { chromium } = require("playwright");

const here = __dirname;
const outDir = path.join(here, "..", "..", "assets");
const diagrams = { flow: "flow.html", "4k-trap": "context.html" };

(async () => {
  const names = process.argv.slice(2).length ? process.argv.slice(2) : Object.keys(diagrams);
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 1000, height: 800 }, deviceScaleFactor: 2 });
  for (const name of names) {
    for (const theme of ["dark", "light"]) {
      await page.goto(`file://${path.join(here, diagrams[name])}?theme=${theme}`);
      await page.evaluate(() => document.fonts.ready);
      const ok = await page.evaluate(() => document.fonts.check('600 20px "Host Grotesk"'));
      if (!ok) throw new Error("Host Grotesk did not load");
      const file = path.join(outDir, `diagram-${name}-${theme}.png`);
      await page.locator(".canvas").screenshot({ path: file });
      console.log("wrote", file);
    }
  }
  await browser.close();
})();
