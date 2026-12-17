// Captures the README screenshots from the viewer running on localhost.
//   SIMCAPTURE_DATA=var/run SIMCAPTURE_INDEX=var/dataset uv run uvicorn simcapture.api:app --port 8000,
//   npm run dev, then: EPISODE=s11-003 FRAME=60 node screenshots.mjs
import { chromium } from "playwright";

const BASE = process.env.BASE ?? "http://localhost:5173";
const EPISODE = process.env.EPISODE;
const FRAME = process.env.FRAME ?? "60";
const OUT = "../docs/screenshots";
const browser = await chromium.launch();
const page = await (
  await browser.newContext({ viewport: { width: 1440, height: 1000 }, deviceScaleFactor: 2 })
).newPage();

async function shot(name) {
  await page.waitForLoadState("networkidle");
  await page.waitForTimeout(800);
  await page.screenshot({ path: `${OUT}/${name}.png` });
  console.log(`${name}.png`);
}

await page.goto(`${BASE}/?view=dataset`);
await page.getByText("Scene configurations").first().waitFor();
await shot("dataset");

await page.goto(`${BASE}/?view=episodes`);
await page.getByText("episodes", { exact: false }).first().waitFor();
await page.waitForTimeout(1500);
await shot("episodes");

for (const [kind, name] of [["rgb", "episode"], ["depth", "depth"], ["seg", "segmentation"]]) {
  await page.goto(`${BASE}/?view=episode&episode=${EPISODE}&frame=${FRAME}&kind=${kind}`);
  await page.getByText("Randomized for this episode").waitFor();
  await shot(name);
}

await browser.close();
