// Run against an isolated station started with --mock --no-autostart --keep.
const { before, after, test } = require("node:test");
const assert = require("node:assert/strict");
const { chromium } = require("playwright-core");

const url = process.env.QWEN_STATION_TEST_URL;
let browser;
before(async () => {
  const state = await (await fetch(url + "/api/state")).json();
  assert.equal(state.station.mock, true, "Dashboard tests require an isolated mock station");
  browser = await chromium.launch({ executablePath: process.env.CHROME_PATH });
});
after(async () => { await browser?.close(); });

async function dashboard(t) {
  const page = await browser.newPage();
  t.after(() => page.context().close());
  page.setDefaultTimeout(4500);
  await page.goto(url);
  await page.locator("#preset option").first().waitFor({state:"attached"});
  return page;
}

test("a preset survives leaving the selector and a status refresh", async t => {
  const page = await dashboard(t);
  const select = page.locator("#preset");
  const original = await select.inputValue();
  const next = await select.locator("option").evaluateAll((options, current) =>
    options.find(o => o.value !== current).value, original);
  await select.selectOption(next);
  await page.locator("#primary").focus();
  await page.evaluate(() => poll());
  assert.equal(await select.inputValue(), next);
  let submitted;
  await page.route("**/api/start", route => {
    submitted = route.request().postDataJSON().preset;
    return route.fulfill({json:{ok:true}});
  });
  await page.locator("#primary").click();
  assert.equal(submitted, next);
});

test("a rejected action explains the failure after the next successful refresh", async t => {
  const page = await dashboard(t);
  await page.route("**/api/start", route => route.fulfill({status:409, json:{error:"Finish the setup first"}}));
  await page.locator("#primary").click();
  await page.evaluate(() => poll());
  await page.locator("#banner").filter({hasText:"Finish the setup first"}).waitFor();
});

test("rejected quit keeps the dashboard usable", async t => {
  const page = await dashboard(t);
  await page.route("**/api/quit", route => route.fulfill({status:403,body:"Forbidden"}));
  await page.locator("#quit").click();
  await page.locator("#banner").filter({hasText:/quit|403|reload/i}).waitFor();
  await page.locator("#openSettings").click();
  await page.locator("dialog[open]").waitFor();
});

test("first launch selects the Basalt model with one click", async t => {
  const page = await dashboard(t);
  await page.route("**/api/state?**", async route => {
    const data = await (await route.fetch()).json();
    data.setup = {...data.setup, state:"needed", reason:"install", location:"/models", checks:[]};
    await route.fulfill({json:data});
  });
  const requests = [];
  await page.route("**/api/model/switch", route => {
    requests.push(route.request().postDataJSON());
    return route.fulfill({json:{ok:true}});
  });
  await page.evaluate(() => poll());
  const firstModel = page.locator("#notice [data-switch-model]").first();
  assert.equal(await firstModel.getAttribute("data-switch-model"), "qwen4-basalt");
  assert.match(await firstModel.textContent(), /Default/);
  await firstModel.click();
  assert.deepEqual(requests, [{weights:"qwen4-basalt"}]);
});

test("a failed fresh Linux setup can change its location", async t => {
  const page = await dashboard(t);
  let setupState = "failed";
  await page.route("**/api/state?**", async route => {
    const data = await (await route.fetch()).json();
    data.setup = {...data.setup, state:setupState, platform:"linux", reason:"install", location:"/old/engine",
                  error:"No space left on device", started_at:data.now - 60, finished_at:data.now - 40, steps:[], checks:[]};
    await route.fulfill({json:data});
  });
  await page.route("**/api/setup/check", route => {
    setupState = "needed";
    return route.fulfill({json:{ok:true}});
  });
  await page.evaluate(() => poll());
  assert.equal(await page.locator("#elapsed").textContent(), "00:20");
  await page.getByRole("button",{name:"Change folder"}).click();
  await page.locator("#setupOptions summary").click();
  const location = page.locator("#setupLocation");
  await location.fill("/new/engine");
  let submitted;
  await page.route("**/api/setup/start", route => {
    submitted = route.request().postDataJSON().location;
    return route.fulfill({json:{ok:true}});
  });
  await page.getByRole("button",{name:"Set up",exact:true}).click();
  assert.equal(submitted, "/new/engine");
});

test("overlapping refreshes share a single state request", async t => {
  const page = await dashboard(t);
  let pending = 0, peak = 0;
  await page.route("**/api/state?**", async route => {
    peak = Math.max(peak, ++pending);
    const response = await route.fetch();
    await new Promise(resolve => setTimeout(resolve, 120));
    await route.fulfill({response});
    pending--;
  });
  await page.evaluate(() => Promise.all([poll(), poll()]));
  assert.equal(peak, 1);
});

test("when clipboard access is denied the new key is selected for manual copy", async t => {
  const page = await dashboard(t);
  await page.evaluate(() => Object.defineProperty(navigator, "clipboard", {
    value: {writeText: async () => {throw new Error("Permission denied");}}
  }));
  await page.locator("#openSettings").click();
  await page.locator("#keyNew").click();
  await page.locator("#keyCopy").click();
  assert.ok(await page.evaluate(() => {
    const value = document.getElementById("keyValue").textContent;
    return value.length > 0 && window.getSelection().toString() === value;
  }), "select the displayed value when automatic copying fails");
  await page.locator("#settingsMessage").filter({hasText:/Ctrl\+C|manually/}).waitFor();
});

test("save settings and start and stop the mock model from the dashboard", async t => {
  const page = await dashboard(t);
  page.on("dialog", dialog => dialog.accept());
  await page.locator("#openSettings").click();
  const slots = page.locator("#slots");
  await page.locator("#settings[open]").waitFor();
  const original = await slots.inputValue();
  const next = original === "2" ? "3" : "2";
  await slots.fill("999");
  await page.locator("#settingsSave").click();
  await page.locator('[data-key="slots"][data-invalid] .err').waitFor();
  await slots.fill(next);
  await page.locator("#settingsSave").click();
  await page.locator("dialog").waitFor({state:"hidden"});
  await page.locator("#openSettings").click();
  assert.equal(await slots.inputValue(), next);
  await slots.fill(original);
  await page.locator("#settingsSave").click();
  await page.locator("dialog").waitFor({state:"hidden"});
  await page.locator("#primary").click();
  await page.locator("#stateLabel").filter({hasText:/^Ready$/}).waitFor({timeout:60000});
  await page.locator("#liveTelemetry").waitFor({state:"visible"});
  await page.locator("#statsSection").waitFor({state:"visible"});
  await page.locator("#primary").click();
  await page.locator("#stateLabel").filter({hasText:/^Stopped$/}).waitFor({timeout:30000});
});

test("enabling main session first bumps slots to 2 and persists subagent context", async t => {
  const page = await dashboard(t);
  await page.locator("#openSettings").click();
  await page.locator("#slots").fill("1");
  await page.locator("#mainFirst").check();
  assert.equal(await page.locator("#slots").inputValue(), "2");
  await page.locator("#subagentContext").waitFor({state:"visible"});
  await page.locator("#subagentContext").selectOption("131072");
  await page.locator("#settingsSave").click();
  await page.locator("dialog").waitFor({state:"hidden"});
  await page.locator("#openSettings").click();
  assert.equal(await page.locator("#mainFirst").isChecked(), true);
  assert.equal(await page.locator("#slots").inputValue(), "2");
  assert.equal(await page.locator("#subagentContext").inputValue(), "131072");
  // Restore defaults
  await page.locator("#mainFirst").uncheck();
  await page.locator("#slots").fill("1");
  await page.locator("#settingsSave").click();
  await page.locator("dialog").waitFor({state:"hidden"});
});

test("quick setup profiles and collapsed advanced drawer work cleanly", async t => {
  const page = await dashboard(t);
  await page.locator("#openSettings").click();
  assert.equal(await page.locator("#advancedSection").evaluate(el => el.open), false);
  await page.locator("#presetQuality").click();
  assert.equal(await page.locator("#weights").inputValue(), "gdnfp4");
  assert.equal(await page.locator("#kvCache").inputValue(), "fp8");
  assert.equal(await page.locator("#precisionBoost").inputValue(), "decode");
  await page.locator("#advancedSection summary").click();
  await page.locator("#precisionBoost").selectOption("all");
  assert.match(await page.locator("#extraEnv").inputValue(), /Q27_ACT_A4X2=all/);
  await page.locator("#presetMulti").click();
  assert.equal(await page.locator("#mainFirst").isChecked(), true);
  assert.equal(await page.locator("#slots").inputValue(), "2");
  assert.equal(await page.locator("#precisionBoost").inputValue(), "decode");
  assert.equal(await page.locator("#extraEnv").inputValue(), "");
  await page.locator("#settingsCancel").click();
  await page.locator("dialog").waitFor({state:"hidden"});
});

test("Basalt quick setup preserves the chosen model and placement", async t => {
  const page = await dashboard(t);
  await page.locator("#openSettings").click();
  await page.locator("#advancedSection summary").click();
  await page.locator("#weights").selectOption("qwen4-basalt");
  assert.equal(await page.locator("#basaltMemory").inputValue(), "auto");
  await page.locator("#basaltMemory").selectOption("ssd");
  await page.locator("#presetFast").click();
  assert.equal(await page.locator("#slots").inputValue(), "1");
  assert.notEqual(await page.locator("#spec").inputValue(), "none");
  await page.locator("#presetQuality").click();
  assert.equal(await page.locator("#spec").inputValue(), "none");
  await page.locator("#presetMulti").click();
  assert.equal(await page.locator("#slots").inputValue(), "4");
  assert.match(await page.locator("#slotsNote").innerText(), /1,048,576.*elastic/);
  assert.equal(await page.locator("#weights").inputValue(), "qwen4-basalt");
  assert.equal(await page.locator("#basaltMemory").inputValue(), "ssd");
  await page.locator("#settingsCancel").click();
});

test("specialized models area lists all 4 verified variants and switches cleanly in mock mode", async t => {
  const page = await dashboard(t);
  await page.locator("#modelsSection").waitFor({state:"visible"});
  assert.equal(await page.locator("#extraModels .mcard").count(), 4);
  // Filter tabs narrow the catalog cleanly and return to all models.
  await page.locator('#modelFilter [data-mfilter="qwen4"]').click();
  assert.equal(await page.locator("#extraGroup").isVisible(), false);
  assert.equal(await page.locator("#stdModels .mcard").count(), 5);
  await page.locator('#modelFilter [data-mfilter="qwen38"]').click();
  assert.equal(await page.locator("#extraGroup").isVisible(), true);
  assert.equal(await page.locator("#stdModels .mcard").count(), 2);
  await page.locator('#modelFilter [data-mfilter="all"]').click();
  assert.equal(await page.locator("#stdModels .mcard").count(), 7);
  const whitehatBtn = page.locator('[data-model-id="whitehat"] [data-switch-model="whitehat"]');
  await whitehatBtn.click();
  await page.locator("#activeModelChip").filter({hasText:/Whitehat Cybersecurity/}).waitFor({timeout:15000});
  // Opening Settings while a specialized model is active must populate #weights and allow saving cleanly.
  await page.locator("#openSettings").click();
  await page.locator("#settings[open]").waitFor();
  assert.equal(await page.locator("#weights option").count(), 11);
  assert.equal(await page.locator("#weights").inputValue(), "whitehat");
  await page.locator("#settingsSave").click();
  await page.locator("dialog").waitFor({state:"hidden"});
  const generation = await page.evaluate(() => store.state.generation);
  await page.locator('#stdModels [data-switch-model="gittensor"]').click();
  await page.locator("#activeModelChip").filter({hasText:/Gittensor NVFP4/}).waitFor({timeout:15000});
  await page.waitForFunction(previous => store.state.generation > previous && store.state.state === "ready",
                             generation, {timeout: 60000});
});

test("Qwen4 can be selected and switched back from the model catalog", async t => {
  const page = await dashboard(t);
  page.on("dialog", dialog => dialog.accept());
  for (const [weights, model] of [["qwen4", "qwen4-35b-a3b"], ["qwen4-q6", "qwen4-35b-a3b-q6-k"], ["qwen4-q8", "qwen4-35b-a3b-q8-0"], ["qwen4-nvfp4", "qwen4-35b-a3b-nvfp4"]]) {
    const generation = await page.evaluate(() => store.state.generation);
    await page.locator(`#stdModels [data-switch-model="${weights}"]`).click();
    await page.waitForFunction(previous => store.state.generation > previous && store.state.state === "ready",
                               generation, {timeout: 60000});
    await page.locator("#modelId").filter({hasText: model}).waitFor();
    await page.locator("#stateLabel").filter({hasText:/^Ready$/}).waitFor({timeout:60000});
    assert.equal(await page.locator("#modelId").innerText(), model);
    await page.locator("#openSettings").click();
    await page.locator("#settings[open]").waitFor();
    assert.equal(await page.locator("#weights").inputValue(), weights);
    assert.equal(await page.locator("#qwen4Profile").inputValue(), "coding");
    assert.match(await page.locator("#slotsNote").innerText(), /1,048,576 tokens per slot/);
    assert.equal(await page.locator("#slots").isVisible(), false);
    await page.locator("#qwen4Profile").selectOption("coding-ram");
    assert.equal(await page.locator("#slots").isVisible(), false);
    assert.match(await page.locator("#slotsNote").innerText(), /1,048,576 tokens per slot.*system RAM/);
    await page.locator("#presetMulti").click();
    assert.equal(await page.locator("#weights").inputValue(), weights);
    assert.equal(await page.locator("#qwen4Profile").inputValue(), "coding-agents");
    assert.equal(await page.locator("#slots").inputValue(), "4");
    assert.equal(await page.locator("#presetMulti").getAttribute("aria-pressed"), "true");
    assert.match(await page.locator("#slotsNote").innerText(), /1,048,576 shared tokens/);
    await page.locator("#qwen4Profile").selectOption("throughput");
    assert.equal(await page.locator("#slots").isVisible(), true);
    assert.match(await page.locator("#slotsNote").innerText(), /Up to two concurrent requests/);
    if (weights === "qwen4-q8") {
      const restartAfterSave = async () => {
        const response = page.waitForResponse(r => r.url().endsWith("/api/settings") && r.request().method() === "POST");
        await page.locator("#settingsSave").click();
        const result = await (await response).json();
        assert.equal(result.ok, true, JSON.stringify(result));
        assert.ok(result.pending.includes("qwen4_profile"));
        assert.ok(result.pending.every(k => ["qwen4_profile", "slots"].includes(k)));
        await page.locator("#settingsRestart").click();
      };
      await page.locator("#presetMulti").click();
      await restartAfterSave();
      await page.waitForFunction(() => {
        const s = store.state;
        return s.state === "ready" && s.model.qwen4_profile === "coding-agents" && s.model.context === 1048576 && s.model.max_seqs === 4;
      }, null, {timeout: 60000});
      await page.locator("#openSettings").click();
      await page.locator("#settings[open]").waitFor();
      await page.locator("#qwen4Profile").selectOption("throughput");
      const expected = 65536 / Math.min(2, Number(await page.locator("#slots").inputValue()));
      await restartAfterSave();
      await page.waitForFunction(ctx => {
        const s = store.state;
        return s.state === "ready" && s.model.qwen4_profile === "throughput" && s.model.context === ctx;
      }, expected, {timeout: 60000});
      await page.locator("#openSettings").click();
      await page.locator("#settings[open]").waitFor();
      assert.equal(await page.locator("#qwen4Profile").inputValue(), "throughput");
      await page.locator("#qwen4Profile").selectOption("coding-ram");
      await restartAfterSave();
      await page.waitForFunction(() => {
        const s = store.state;
        return s.state === "ready" && s.model.qwen4_profile === "coding-ram" && s.model.context === 1048576 && s.model.max_seqs === 1;
      }, null, {timeout: 60000});
      await page.locator("#openSettings").click();
      await page.locator("#settings[open]").waitFor();
      assert.equal(await page.locator("#qwen4Profile").inputValue(), "coding-ram");
      await page.locator("#qwen4Profile").selectOption("coding");
      await restartAfterSave();
      await page.waitForFunction(() => {
        const s = store.state;
        return s.state === "ready" && s.model.qwen4_profile === "coding" && s.model.context === 1048576 && s.model.max_seqs === 1;
      }, null, {timeout: 60000});
      await page.locator("#openSettings").click();
      await page.locator("#settings[open]").waitFor();
    } else {
      await page.locator("#qwen4Profile").selectOption("coding");
    }
    assert.match(await page.locator("#connectList").innerText(), new RegExp(model));
    await page.locator(weights === "qwen4-q8" ? "#settingsSave" : "#settingsCancel").click();
    await page.locator("dialog").waitFor({state:"hidden"});
  }
  await page.locator('#stdModels [data-switch-model="gittensor"]').click();
  await page.locator("#title").filter({hasText:"Qwen3.8 27B"}).waitFor();
});
