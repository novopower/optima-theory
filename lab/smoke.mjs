import { chromium } from "playwright";
import assert from "node:assert/strict";
import { pathToFileURL } from "node:url";
import { resolve } from "node:path";
const browser = await chromium.launch(
  process.env.CI ? {} : { channel: "chrome" },
);
try {
  for (const [width, height] of [
    [1440, 940],
    [390, 844],
  ]) {
    const page = await browser.newPage({
      viewport: { width, height },
      hasTouch: width < 500,
    });
    page.setDefaultTimeout(4000);
    const errors = [];
    page.on("pageerror", (err) => errors.push(err.message));
    const url =
      process.env.LAB_URL || pathToFileURL(resolve("dist/index.html")).href;
    await page.goto(url);
    await page.waitForSelector("#surface");
    const click = (id) => page.click("#" + id);
    assert(await page.evaluate(() => document.body.scrollWidth <= innerWidth));
    await click("play");
    await page.waitForFunction(
      () => Number(document.querySelector("#time").value) > 32,
    );
    await click("play");
    await click("reset");
    await click("step");
    assert.equal(await page.inputValue("#time"), "1");
    await click("two");
    await click("three");
    await click("expand");
    await click("expand");
    await click("lang");
    await click("theory");
    await click("close");
    for (let i = 0; i < 4; i++) await page.selectOption("#scene", String(i));
    for (let i = 0; i < 3; i++) {
      await click("cases");
      await click("preset" + i);
    }
    assert.match(
      await page.textContent("#position"),
      /-1.8024.*2.1159.*0.6465/,
    );
    await click("all");
    await click("a1");
    await click("defaults");
    await page.locator("#lr").press("ArrowRight");
    await page.locator("#beta").press("ArrowLeft");
    if (url.startsWith("file:")) {
      await click("share");
      const code = await page.inputValue("#url");
      assert(code.startsWith("#s=3"));
      await page.goto("about:blank");
      await page.goto(url + code);
      assert.equal(await page.inputValue("#scene"), "3");
      assert.equal(await page.isChecked("#a1"), false);
    } else {
      await page.evaluate(() =>
        Object.defineProperty(navigator, "clipboard", {
          value: {
            writeText: async (link) => {
              window.shared = link;
            },
          },
        }),
      );
      await click("share");
      const shared = await page.evaluate(() => window.shared);
      assert(shared.startsWith(url + "#s=3"));
      await page.goto("about:blank");
      await page.goto(shared);
      assert.equal(await page.inputValue("#scene"), "3");
      assert.equal(await page.isChecked("#a1"), false);
    }
    assert.deepEqual(errors, []);
    console.log(width, "passed");
    await page.close();
  }
} finally {
  await browser.close();
}
