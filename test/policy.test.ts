import assert from "node:assert/strict";
import test from "node:test";
import type { ContextWindowBand } from "../src/config.ts";
import { derivePolicy } from "../src/policy.ts";

function band(
  upToContextTokens: ContextWindowBand["upToContextTokens"],
  fractionOfWindow: number,
  maxUsedTokens: number,
  keepRecentTokens: number,
): ContextWindowBand {
  return {
    upToContextTokens,
    compactAt: { fractionOfWindow, maxUsedTokens },
    keepRecentTokens,
  };
}

const exampleBands: ContextWindowBand[] = [
  band(200000, 0.67, 150000, 25000),
  band(500000, 0.8, 400000, 40000),
  band("infinite", 0.5, 400000, 50000),
];

test("policy selects the first band whose ceiling covers the full model window", () => {
  // Exactly at a ceiling belongs to that band (inclusive upper bound).
  const atCeiling = derivePolicy(exampleBands, 200000);
  assert.equal(atCeiling?.compactionThreshold, 134000);
  assert.equal(atCeiling?.effectiveKeep, 25000);
  assert.equal(atCeiling?.summaryWindowNeeded, 119900);

  const belowCeiling = derivePolicy(exampleBands, 199999);
  assert.ok(belowCeiling);
  assert.ok(Math.abs(belowCeiling.compactionThreshold - 133999.33) < 1e-6);
  assert.equal(belowCeiling.effectiveKeep, 25000);
  assert.equal(belowCeiling.summaryWindowNeeded, 119900);

  // Just above a ceiling belongs to the next band.
  const justAbove = derivePolicy(exampleBands, 200001);
  assert.ok(justAbove);
  assert.ok(Math.abs(justAbove.compactionThreshold - 160000.8) < 1e-6);
  assert.equal(justAbove.effectiveKeep, 40000);
  assert.equal(justAbove.summaryWindowNeeded, 132001);

  const atSecondCeiling = derivePolicy(exampleBands, 500000);
  assert.equal(atSecondCeiling?.compactionThreshold, 400000);
  assert.equal(atSecondCeiling?.effectiveKeep, 40000);
  assert.equal(atSecondCeiling?.summaryWindowNeeded, 396000);

  const aboveSecondCeiling = derivePolicy(exampleBands, 500001);
  assert.ok(aboveSecondCeiling);
  assert.ok(Math.abs(aboveSecondCeiling.compactionThreshold - 250000.5) < 1e-6);
  assert.equal(aboveSecondCeiling.effectiveKeep, 50000);
  assert.equal(aboveSecondCeiling.summaryWindowNeeded, 220001);

  // The infinite band caps used tokens at 400k even for a 1M window.
  const largest = derivePolicy(exampleBands, 1000000);
  assert.equal(largest?.compactionThreshold, 400000);
  assert.equal(largest?.effectiveKeep, 50000);
  assert.equal(largest?.summaryWindowNeeded, 385000);
});

test("a single infinite band covers every window size", () => {
  const bands = [band("infinite", 0.8, 400000, 50000)];

  const large = derivePolicy(bands, 2000000);
  assert.equal(large?.compactionThreshold, 400000);
  assert.equal(large?.effectiveKeep, 50000);
  assert.equal(large?.summaryWindowNeeded, 385000);

  const small = derivePolicy(bands, 1000);
  assert.equal(small?.compactionThreshold, 800);
  assert.equal(small?.effectiveKeep, 500);
  assert.equal(small?.summaryWindowNeeded, 330);
});

test("threshold is the earliest of fraction, used-token cap, and the 90% backstop", () => {
  // Fraction binds: 50% of 100k, below the 80k cap and the 90k backstop.
  const fractionBinds = derivePolicy([band("infinite", 0.5, 80000, 10000)], 100000);
  assert.equal(fractionBinds?.compactionThreshold, 50000);
  assert.equal(fractionBinds?.summaryWindowNeeded, 44000);

  // Used-token cap binds: 60k, below 80% of the window and the backstop.
  const capBinds = derivePolicy([band("infinite", 0.8, 60000, 10000)], 100000);
  assert.equal(capBinds?.compactionThreshold, 60000);
  assert.equal(capBinds?.summaryWindowNeeded, 55000);

  // Backstop binds: neither 100% of the window nor the 200k cap may trigger at 100k.
  const backstopBinds = derivePolicy([band("infinite", 1, 200000, 5000)], 100000);
  assert.equal(backstopBinds?.compactionThreshold, 90000);
  assert.equal(backstopBinds?.summaryWindowNeeded, 93500);

  // A small cap is a true maximum: there is no 10% lower floor raising it.
  const trueSmallCap = derivePolicy([band("infinite", 0.5, 5000, 10000)], 100000);
  assert.equal(trueSmallCap?.compactionThreshold, 5000);
  assert.equal(trueSmallCap?.effectiveKeep, 10000);
  assert.equal(trueSmallCap?.summaryWindowNeeded, 0);

  const zeroFraction = derivePolicy([band("infinite", 0, 100000, 10000)], 100000);
  assert.equal(zeroFraction?.compactionThreshold, 0);
  assert.equal(zeroFraction?.summaryWindowNeeded, 0);
});

test("retention is capped by half the full window, independent of the trigger", () => {
  const capped = derivePolicy([band("infinite", 0.85, 100000, 25000)], 20000);
  assert.equal(capped?.effectiveKeep, 10000);
  assert.equal(capped?.compactionThreshold, 17000);
  assert.equal(capped?.summaryWindowNeeded, 7700);

  const unchanged = derivePolicy([band("infinite", 0.85, 100000, 8000)], 20000);
  assert.equal(unchanged?.effectiveKeep, 8000);

  const fractionalWindow = derivePolicy([band("infinite", 0.85, 100000, 10000)], 20001);
  assert.equal(fractionalWindow?.effectiveKeep, 10000);

  // Retention may exceed the trigger; that relation never shrinks it.
  const keepAboveThreshold = derivePolicy([band("infinite", 0.1, 9000, 25000)], 10000);
  assert.equal(keepAboveThreshold?.compactionThreshold, 1000);
  assert.equal(keepAboveThreshold?.effectiveKeep, 5000);
  assert.equal(keepAboveThreshold?.summaryWindowNeeded, 0);

  // Changing only the trigger inputs leaves retention untouched.
  const lowTrigger = derivePolicy([band("infinite", 0.5, 400000, 25000)], 100000);
  const highTrigger = derivePolicy([band("infinite", 0.8, 400000, 25000)], 100000);
  assert.equal(lowTrigger?.compactionThreshold, 50000);
  assert.equal(highTrigger?.compactionThreshold, 80000);
  assert.equal(lowTrigger?.effectiveKeep, 25000);
  assert.equal(highTrigger?.effectiveKeep, 25000);
});

test("summary capacity uses the 1.10 padding without binary-floating-point overshoot", () => {
  const policy = derivePolicy([band("infinite", 0.8, 400000, 50000)], 500000);
  assert.equal(policy?.compactionThreshold, 400000);
  assert.equal(policy?.effectiveKeep, 50000);
  assert.equal(policy?.summaryWindowNeeded, 385000);

  const small = derivePolicy([band("infinite", 0.8, 800, 0)], 1000);
  assert.equal(small?.compactionThreshold, 800);
  assert.equal(small?.summaryWindowNeeded, 880);
});

test("threshold remains numeric rather than floored", () => {
  const policy = derivePolicy([band("infinite", 0.667, 1000, 0)], 1001);
  assert.ok(policy);
  assert.ok(Math.abs(policy.compactionThreshold - 667.667) < 1e-6);
  assert.notEqual(policy.compactionThreshold, Math.floor(policy.compactionThreshold));
  assert.equal(policy.summaryWindowNeeded, 735);
});

test("policy refuses unusable model windows, missing bands, and unmatched windows", () => {
  for (const window of [0, -1, NaN, Infinity, -Infinity]) {
    assert.equal(derivePolicy(exampleBands, window), null);
  }
  assert.equal(derivePolicy([], 1000), null);

  // derivePolicy stays safe even for a finite-only list (the parser requires
  // a final "infinite" band): at the ceiling it matches, above it does not.
  const finiteOnly = [band(100, 0.2, 100, 10)];
  assert.equal(derivePolicy(finiteOnly, 100)?.compactionThreshold, 20);
  assert.equal(derivePolicy(finiteOnly, 101), null);
});
