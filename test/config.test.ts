import assert from "node:assert/strict";
import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";
import type { Api, Model } from "@earendil-works/pi-ai";
import type { ModelRegistry } from "@earendil-works/pi-coding-agent";
import {
  loadConfig,
  nativeAutoDisabled,
  parseConfig,
  resolveNativeKeepRecentTokens,
  setupWarnings,
  type HostSettings,
} from "../src/config.ts";

function makeModel(
  provider: string,
  id: string,
  options: { reasoning?: boolean; thoughtMap?: Model<Api>["thinkingLevelMap"] } = {},
): Model<Api> {
  return {
    provider,
    id,
    type: "chat",
    reasoning: options.reasoning ?? true,
    ...(options.thoughtMap ? { thinkingLevelMap: options.thoughtMap } : {}),
  } as unknown as Model<Api>;
}

function registryWith(
  models: Model<Api>[],
  calls: Array<{ provider: string; id: string }> = [],
): ModelRegistry {
  return {
    find(provider: string, id: string) {
      calls.push({ provider, id });
      return models.find((model) => model.provider === provider && model.id === id);
    },
  } as unknown as ModelRegistry;
}

function validRaw() {
  return {
    contextWindowBands: [
      {
        fromContextTokens: 0,
        reserve: { fraction: 0.33, capTokens: 50000 },
        keepRecentTokens: 25000,
      },
      {
        fromContextTokens: 200000,
        reserve: { fraction: 0.2, capTokens: 150000 },
        keepRecentTokens: 40000,
      },
    ],
    summary: { model: "current" },
  };
}

const cheap = makeModel("test", "cheap");

function assertInvalid(raw: unknown, pattern: RegExp, path = "/tmp/policy.json"): void {
  assert.throws(
    () => parseConfig(raw, registryWith([cheap]), path),
    (error: unknown) => {
      assert.ok(error instanceof Error);
      assert.ok(error.message.includes(path));
      assert.match(error.message, pattern);
      return true;
    },
  );
}

const validConfigPath = "/tmp/pi-customized-compaction-config-test.json";

test("parseConfig accepts current and validates the full policy shape", () => {
  const parsed = parseConfig(validRaw(), registryWith([cheap]), validConfigPath);
  assert.equal(parsed.contextWindowBands.length, 2);
  assert.equal(parsed.contextWindowBands[0].reserve.capTokens, 50000);
  assert.deepEqual(parsed.summary, { model: "current" });
});

test("parseConfig rejects non-object roots, missing fields, and unknown keys", () => {
  for (const raw of [null, [], "text", 5]) {
    assertInvalid(raw, /root: expected a JSON object/);
  }

  const missingBands = validRaw() as Record<string, unknown>;
  delete missingBands.contextWindowBands;
  assertInvalid(missingBands, /contextWindowBands.*required/);

  const missingSummary = validRaw() as Record<string, unknown>;
  delete missingSummary.summary;
  assertInvalid(missingSummary, /summary.*required/);

  const extra = validRaw() as Record<string, unknown>;
  extra.defaults = {};
  assertInvalid(extra, /root: unknown key "defaults"/);
});

test("parseConfig validates bands, floors, reserve, and integer fields", () => {
  const nonArray = validRaw();
  (nonArray as { contextWindowBands: unknown }).contextWindowBands = {};
  assertInvalid(nonArray, /contextWindowBands: expected an array/);

  const empty = validRaw();
  empty.contextWindowBands = [];
  assertInvalid(empty, /contextWindowBands: expected at least one band/);

  const bandNotObject = validRaw();
  (bandNotObject.contextWindowBands as unknown[])[0] = [];
  assertInvalid(bandNotObject, /contextWindowBands\[0\]: expected an object/);

  const unknownBand = validRaw() as { contextWindowBands: Array<Record<string, unknown>> };
  unknownBand.contextWindowBands[0].extra = true;
  assertInvalid(unknownBand, /contextWindowBands\[0\]: unknown key "extra"/);

  for (const key of ["fromContextTokens", "reserve", "keepRecentTokens"]) {
    const raw = validRaw() as { contextWindowBands: Array<Record<string, unknown>> };
    delete raw.contextWindowBands[0][key];
    assertInvalid(raw, new RegExp(`contextWindowBands\\[0\\]\\.${key}.*required`));
  }

  for (const bad of [-1, 1.5, "10", null, Number.MAX_SAFE_INTEGER + 1]) {
    const floor = validRaw();
    floor.contextWindowBands[0].fromContextTokens = bad as number;
    assertInvalid(floor, /contextWindowBands\[0\]\.fromContextTokens: expected a non-negative safe integer/);

    const keep = validRaw();
    keep.contextWindowBands[0].keepRecentTokens = bad as number;
    assertInvalid(keep, /contextWindowBands\[0\]\.keepRecentTokens: expected a non-negative safe integer/);

    const cap = validRaw();
    cap.contextWindowBands[0].reserve.capTokens = bad as number;
    assertInvalid(cap, /contextWindowBands\[0\]\.reserve\.capTokens: expected a non-negative safe integer/);
  }

  const reserveNotObject = validRaw();
  (reserveNotObject.contextWindowBands[0] as { reserve: unknown }).reserve = null;
  assertInvalid(reserveNotObject, /contextWindowBands\[0\]\.reserve: expected an object/);

  const unknownReserve = validRaw() as { contextWindowBands: Array<{ reserve: Record<string, unknown> }> };
  unknownReserve.contextWindowBands[0].reserve.extra = 1;
  assertInvalid(unknownReserve, /contextWindowBands\[0\]\.reserve: unknown key "extra"/);

  for (const key of ["fraction", "capTokens"]) {
    const raw = validRaw() as { contextWindowBands: Array<{ reserve: Record<string, unknown> }> };
    delete raw.contextWindowBands[0].reserve[key];
    assertInvalid(raw, new RegExp(`contextWindowBands\\[0\\]\\.reserve\\.${key}.*required`));
  }

  for (const fraction of [-0.01, 1.01, NaN, Infinity, "0.5", null]) {
    const raw = validRaw();
    raw.contextWindowBands[0].reserve.fraction = fraction as number;
    assertInvalid(raw, /contextWindowBands\[0\]\.reserve\.fraction: expected a finite number in \[0, 1\]/);
  }

  const nonZeroFirst = validRaw();
  nonZeroFirst.contextWindowBands[0].fromContextTokens = 1;
  assertInvalid(nonZeroFirst, /contextWindowBands\[0\]\.fromContextTokens must be 0/);

  const unsorted = validRaw();
  unsorted.contextWindowBands[1].fromContextTokens = 0;
  assertInvalid(unsorted, /contextWindowBands\[1\]\.fromContextTokens must be strictly greater/);

  const outOfOrder = validRaw();
  outOfOrder.contextWindowBands.push({
    fromContextTokens: 150000,
    reserve: { fraction: 0.25, capTokens: 40000 },
    keepRecentTokens: 30000,
  });
  assertInvalid(outOfOrder, /contextWindowBands\[2\]\.fromContextTokens must be strictly greater/);
});

test("summary config is exactly current or provider/model with thinkingLevel", () => {
  for (const rawSummary of [null, [], "current"]) {
    const raw = validRaw() as { summary: unknown };
    raw.summary = rawSummary;
    assertInvalid(raw, /summary: expected an object/);
  }

  const extra = validRaw() as { summary: Record<string, unknown> };
  extra.summary.extra = true;
  assertInvalid(extra, /summary: unknown key "extra"/);

  const missingModel = validRaw() as { summary: Record<string, unknown> };
  delete missingModel.summary.model;
  assertInvalid(missingModel, /summary\.model is required/);

  for (const model of ["", 1, null]) {
    const raw = validRaw() as { summary: Record<string, unknown> };
    raw.summary.model = model;
    assertInvalid(raw, /summary\.model: expected a non-empty string/);
  }

  const currentWithLevel = validRaw() as { summary: Record<string, unknown> };
  currentWithLevel.summary.thinkingLevel = "low";
  assertInvalid(currentWithLevel, /summary\.thinkingLevel is not allowed when summary\.model is "current"/);

  const missingLevelRaw = validRaw() as { summary: Record<string, unknown> };
  missingLevelRaw.summary.model = "test/cheap";
  assertInvalid(missingLevelRaw, /summary\.thinkingLevel is required/);

  for (const badModel of ["cheap", "/cheap", "test/"]) {
    const raw = validRaw() as { summary: Record<string, unknown> };
    raw.summary = { model: badModel, thinkingLevel: "low" };
    assertInvalid(raw, /summary\.model: expected "current" or "provider\/model-id"/);
  }

  const calls: Array<{ provider: string; id: string }> = [];
  const slashModel = makeModel("test", "family/cheap");
  const raw = validRaw() as { summary: Record<string, unknown> };
  raw.summary = { model: "test/family/cheap", thinkingLevel: "high" };
  const parsed = parseConfig(raw, registryWith([slashModel], calls));
  assert.deepEqual(calls, [{ provider: "test", id: "family/cheap" }]);
  assert.equal(parsed.summary.model === "current" ? null : parsed.summary.model.id, "family/cheap");
  if (parsed.summary.model !== "current") {
    assert.equal(parsed.summary.thinkingLevel, "high");
  }
});

test("summary validation rejects unknown models, non-chat models, and unsupported levels", () => {
  const unknownRegistry = registryWith([cheap]);
  const unknown = validRaw() as { summary: Record<string, unknown> };
  unknown.summary = { model: "test/missing", thinkingLevel: "low" };
  assert.throws(
    () => parseConfig(unknown, unknownRegistry),
    /summary\.model: unresolved model "test\/missing"/,
  );

  const wrongProvider = validRaw() as { summary: Record<string, unknown> };
  wrongProvider.summary = { model: "other/cheap", thinkingLevel: "low" };
  assert.throws(
    () => parseConfig(wrongProvider, unknownRegistry),
    /summary\.model: unresolved model "other\/cheap"/,
  );

  const nonChat = makeModel("test", "cheap");
  (nonChat as unknown as { type: string }).type = "image";
  const rawNonChat = validRaw() as { summary: Record<string, unknown> };
  rawNonChat.summary = { model: "test/cheap", thinkingLevel: "low" };
  assert.throws(
    () => parseConfig(rawNonChat, registryWith([nonChat])),
    /summary\.model: "test\/cheap" is not a chat model/,
  );

  const noReasoning = makeModel("test", "plain", { reasoning: false });
  const rawNoReasoning = validRaw() as { summary: Record<string, unknown> };
  rawNoReasoning.summary = { model: "test/plain", thinkingLevel: "low" };
  assert.throws(
    () => parseConfig(rawNoReasoning, registryWith([noReasoning])),
    /summary\.thinkingLevel: unsupported level "low" for "test\/plain" \(supported: off\)/,
  );

  const optIn = makeModel("test", "cheap", { thoughtMap: { xhigh: "xhigh" } });
  const rawOptIn = validRaw() as { summary: Record<string, unknown> };
  rawOptIn.summary = { model: "test/cheap", thinkingLevel: "xhigh" };
  assert.equal(
    (parseConfig(rawOptIn, registryWith([optIn])).summary as { thinkingLevel: string }).thinkingLevel,
    "xhigh",
  );

  const rawUnsupported = validRaw() as { summary: Record<string, unknown> };
  rawUnsupported.summary = { model: "test/cheap", thinkingLevel: "xhigh" };
  assert.throws(
    () => parseConfig(rawUnsupported, registryWith([cheap])),
    /summary\.thinkingLevel: unsupported level "xhigh" for "test\/cheap"/,
  );

  const rawGlobalBogus = validRaw() as { summary: Record<string, unknown> };
  rawGlobalBogus.summary = { model: "test/cheap", thinkingLevel: "turbo" };
  assert.throws(
    () => parseConfig(rawGlobalBogus, registryWith([cheap])),
    /summary\.thinkingLevel: unsupported level "turbo"/,
  );
});

test("loadConfig reports missing files, malformed JSON, and field paths with the file", async () => {
  const dir = await mkdtemp(join(tmpdir(), "pi-compaction-config-"));
  try {
    const missing = join(dir, "customized-compaction.json");
    await assert.rejects(loadConfig(missing, registryWith([cheap])), (error: unknown) => {
      assert.ok(error instanceof Error);
      assert.match(error.message, /Unable to read customized compaction config/);
      assert.ok(error.message.includes(missing));
      assert.match(error.message, /file not found/);
      assert.ok(error.message.includes(join(dir, "settings.example.json")));
      assert.match(error.message, /Copy .*settings\.example\.json.*edit.*\/reload/);
      return true;
    });

    const malformed = join(dir, "malformed.json");
    await writeFile(malformed, '{"contextWindowBands": [');
    await assert.rejects(loadConfig(malformed, registryWith([cheap])), (error: unknown) => {
      assert.ok(error instanceof Error);
      assert.ok(error.message.includes(malformed));
      assert.match(error.message, /malformed JSON/);
      return true;
    });

    const invalid = join(dir, "invalid.json");
    await writeFile(invalid, JSON.stringify({ contextWindowBands: [], summary: { model: "current" } }));
    await assert.rejects(loadConfig(invalid, registryWith([cheap])), (error: unknown) => {
      assert.ok(error instanceof Error);
      assert.ok(error.message.includes(invalid));
      assert.match(error.message, /contextWindowBands: expected at least one band/);
      return true;
    });

    const valid = join(dir, "valid.json");
    const raw = validRaw() as { summary: Record<string, unknown> };
    raw.summary = { model: "test/cheap", thinkingLevel: "low" };
    await writeFile(valid, JSON.stringify(raw));
    const parsed = await loadConfig(valid, registryWith([cheap]));
    assert.equal(parsed.contextWindowBands.length, 2);
    assert.equal(parsed.summary.model === "current" ? null : parsed.summary.model.provider, "test");
    assert.equal(parsed.summary.model === "current" ? null : parsed.summary.thinkingLevel, "low");
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});

test("native setup checks detect disabled automatic compaction and admission retention", () => {
  const settings = (compaction?: HostSettings["compaction"]): HostSettings =>
    (compaction === undefined ? {} : { compaction }) as HostSettings;

  assert.equal(nativeAutoDisabled(settings({ enabled: false })), true);
  assert.equal(nativeAutoDisabled(settings({ enabled: true })), false);
  assert.equal(nativeAutoDisabled(settings({})), false);
  assert.equal(nativeAutoDisabled(settings()), false);

  const blockedAuto = setupWarnings(settings({ enabled: true, keepRecentTokens: 0 }), cheap);
  assert.equal(blockedAuto.length, 1);
  assert.match(blockedAuto[0], /compaction\.enabled/);
  assert.match(blockedAuto[0], /false/);
  assert.match(blockedAuto[0], /paused/i);

  const unsetAuto = setupWarnings(settings({ keepRecentTokens: 0 }), cheap);
  assert.equal(unsetAuto.length, 1);
  assert.match(unsetAuto[0], /compaction\.enabled/);

  assert.deepEqual(setupWarnings(settings({ enabled: false, keepRecentTokens: 0 }), cheap), []);

  const nonzero = setupWarnings(settings({ enabled: false, keepRecentTokens: 5000 }), cheap);
  assert.equal(nonzero.length, 1);
  assert.match(nonzero[0], /compaction\.keepRecentTokens/);
  assert.match(nonzero[0], /5000/);
  assert.match(nonzero[0], /":? 0|to 0|Set "compaction\.keepRecentTokens": 0/);

  const unsetKeep = setupWarnings(settings({ enabled: false }), cheap);
  assert.equal(unsetKeep.length, 1);
  assert.match(unsetKeep[0], /compaction\.keepRecentTokens/);
  assert.match(unsetKeep[0], /unset/);
});

test("native retention resolution prefers the exact model override and rechecks per model", () => {
  const settings = (compaction: HostSettings["compaction"]): HostSettings =>
    ({ compaction }) as HostSettings;
  const overrideZero = settings({
    enabled: false,
    keepRecentTokens: 7000,
    modelOverrides: {
      "test/cheap": { keepRecentTokens: 0 },
      "other/cheap": { keepRecentTokens: 9000 },
    },
  });
  assert.deepEqual(setupWarnings(overrideZero, cheap), []);
  assert.equal(resolveNativeKeepRecentTokens(overrideZero, cheap), 0);
  assert.equal(resolveNativeKeepRecentTokens(overrideZero), 7000);

  const overrideOn = settings({
    enabled: false,
    keepRecentTokens: 0,
    modelOverrides: { "test/cheap": { keepRecentTokens: 8000 } },
  });
  const warnings = setupWarnings(overrideOn, cheap);
  assert.equal(warnings.length, 1);
  assert.match(warnings[0], /compaction\.modelOverrides\["test\/cheap"\]\.keepRecentTokens/);
  assert.match(warnings[0], /8000/);
  assert.equal(resolveNativeKeepRecentTokens(overrideOn, cheap), 8000);

  const overrideWithoutKeep = settings({
    enabled: false,
    keepRecentTokens: 7000,
    modelOverrides: { "test/cheap": { reserveTokens: 1000 } },
  });
  const fallback = setupWarnings(overrideWithoutKeep, cheap);
  assert.equal(fallback.length, 1);
  assert.match(fallback[0], /compaction\.keepRecentTokens/);
  assert.match(fallback[0], /7000/);
  assert.equal(resolveNativeKeepRecentTokens(overrideWithoutKeep, cheap), 7000);

  const otherModel = makeModel("other", "cheap");
  assert.deepEqual(setupWarnings(overrideOn, otherModel), []);
  const otherWarnings = setupWarnings(overrideOn, cheap);
  assert.equal(otherWarnings.length, 1);

  const invalidValues = settings({
    enabled: false,
    keepRecentTokens: 0,
    modelOverrides: { "test/cheap": { keepRecentTokens: "bad" } },
  } as unknown as HostSettings["compaction"]);
  assert.equal(setupWarnings(invalidValues, cheap).length, 1);
});
