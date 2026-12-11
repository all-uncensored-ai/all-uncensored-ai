// Screenshots chart pages to PNG at 2x. Called by make_charts.py.
// Usage: node render.js jobs.json
// jobs.json: [{"html": "/abs/page.html", "theme": "dark", "out": "/abs/out.png"}, ...]
const fs = require("fs");
let playwright;
try {
  playwright = require("playwright");
} catch (e) {
  playwright = require("/opt/node-tools/node_modules/playwright");
}

async function launch() {
  try {
    return await playwright.chromium.launch();
  } catch (e) {
    // Fall back to an installed Chrome when Playwright's own Chromium is missing.
    for (const p of ["/usr/bin/google-chrome", "/usr/bin/chromium", "/usr/bin/chromium-browser",
                     "C:/Program Files/Google/Chrome/Application/chrome.exe",
                     "C:/Program Files (x86)/Google/Chrome/Application/chrome.exe",
                     "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"]) {
      if (fs.existsSync(p)) return playwright.chromium.launch({ executablePath: p });
    }
    throw e;
  }
}

(async () => {
  const jobs = JSON.parse(fs.readFileSync(process.argv[2], "utf8"));
  const browser = await launch();
  const page = await browser.newPage({ viewport: { width: 900, height: 800 }, deviceScaleFactor: 2 });
  for (const job of jobs) {
    await page.goto("file://" + job.html + "?theme=" + job.theme);
    await page.waitForFunction(() => window.READY === true, null, { timeout: 15000 });
    const ok = await page.evaluate(() => document.fonts.check('600 16px "Host Grotesk"'));
    if (!ok) throw new Error("Host Grotesk did not load");
    const card = await page.$("#card");
    await card.screenshot({ path: job.out });
    console.log("wrote " + job.out);
  }
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
