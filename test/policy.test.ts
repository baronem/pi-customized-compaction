import assert from "node:assert/strict";
import test from "node:test";
import type { ContextWindowBand } from "../src/config.ts";
import { derivePolicy } from "../src/policy.ts";

const exampleBands: ContextWindowBand[] = [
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
  {
    fromContextTokens: 500000,
    reserve: { fraction: 0.5, capTokens: 600000 },
    keepRecentTokens: 50000,
  },
];

test("policy selects the last band at or below the full model window", () => {
  const atFloor = derivePolicy(exampleBands, 200000);
  assert.equal(atFloor?.effectiveReserve, 40000);
  assert.equal(atFloor?.effectiveKeep, 40000);

  const belowFloor = derivePolicy(exampleBands, 199999);
  assert.equal(belowFloor?.effectiveReserve, 50000);
  assert.equal(belowFloor?.compactionThreshold, 149999);
  assert.equal(belowFloor?.effectiveKeep, 25000);
  assert.equal(belowFloor?.summaryWindowNeeded, 137499);

  const largest = derivePolicy(exampleBands, 1000000);
  assert.equal(largest?.effectiveReserve, 500000);
  assert.equal(largest?.compactionThreshold, 500000);
  assert.equal(largest?.effectiveKeep, 50000);
  assert.equal(largest?.summaryWindowNeeded, 495000);
});

test("reserve is clamped to 10% and 90% only after the fraction/cap minimum", () => {
  const lowFraction: ContextWindowBand[] = [
    {
      fromContextTokens: 0,
      reserve: { fraction: 0, capTokens: 100000 },
      keepRecentTokens: 10000,
    },
  ];
  const low = derivePolicy(lowFraction, 100000);
  assert.equal(low?.effectiveReserve, 10000);
  assert.equal(low?.compactionThreshold, 90000);
  assert.equal(low?.summaryWindowNeeded, 88000);

  const lowCapBeatsFraction: ContextWindowBand[] = [
    {
      fromContextTokens: 0,
      reserve: { fraction: 0.5, capTokens: 5000 },
      keepRecentTokens: 10000,
    },
  ];
  const lowCap = derivePolicy(lowCapBeatsFraction, 100000);
  assert.equal(lowCap?.effectiveReserve, 10000);
  assert.equal(lowCap?.compactionThreshold, 90000);

  const highFraction: ContextWindowBand[] = [
    {
      fromContextTokens: 0,
      reserve: { fraction: 1, capTokens: 200000 },
      keepRecentTokens: 5000,
    },
  ];
  const high = derivePolicy(highFraction, 100000);
  assert.equal(high?.effectiveReserve, 90000);
  assert.equal(high?.compactionThreshold, 10000);
  assert.equal(high?.summaryWindowNeeded, 5500);
});

test("retention is capped by half the full window even with a low trigger", () => {
  const band = (keepRecentTokens: number): ContextWindowBand[] => [
    {
      fromContextTokens: 0,
      reserve: { fraction: 0.15, capTokens: 100000 },
      keepRecentTokens,
    },
  ];

  const capped = derivePolicy(band(25000), 20000);
  assert.equal(capped?.effectiveKeep, 10000);
  assert.equal(capped?.compactionThreshold, 17000);
  assert.equal(capped?.summaryWindowNeeded, 7700);

  const unchanged = derivePolicy(band(8000), 20000);
  assert.equal(unchanged?.effectiveKeep, 8000);

  const fractionalWindow = derivePolicy(band(10000), 20001);
  assert.equal(fractionalWindow?.effectiveKeep, 10000);

  const keepAboveThreshold = derivePolicy(
    [
      {
        fromContextTokens: 0,
        reserve: { fraction: 0.9, capTokens: 9000 },
        keepRecentTokens: 25000,
      },
    ],
    10000,
  );
  assert.equal(keepAboveThreshold?.compactionThreshold, 1000);
  assert.equal(keepAboveThreshold?.effectiveKeep, 5000);
  assert.equal(keepAboveThreshold?.summaryWindowNeeded, 0);
});

test("summary capacity uses the 1.10 padding without binary-floating-point overshoot", () => {
  const bands: ContextWindowBand[] = [
    {
      fromContextTokens: 0,
      reserve: { fraction: 0.2, capTokens: 150000 },
      keepRecentTokens: 50000,
    },
  ];
  const policy = derivePolicy(bands, 500000);
  assert.equal(policy?.compactionThreshold, 400000);
  assert.equal(policy?.effectiveKeep, 50000);
  assert.equal(policy?.summaryWindowNeeded, 385000);

  const small = derivePolicy(
    [
      {
        fromContextTokens: 0,
        reserve: { fraction: 0.2, capTokens: 200 },
        keepRecentTokens: 0,
      },
    ],
    1000,
  );
  assert.equal(small?.compactionThreshold, 800);
  assert.equal(small?.summaryWindowNeeded, 880);
});

test("threshold and reserve remain numeric rather than floored", () => {
  const policy = derivePolicy(
    [
      {
        fromContextTokens: 0,
        reserve: { fraction: 0.333, capTokens: 1000 },
        keepRecentTokens: 0,
      },
    ],
    1001,
  );
  assert.ok(policy);
  assert.ok(Math.abs(policy.compactionThreshold - 667.667) < 1e-9);
  assert.notEqual(policy.compactionThreshold, Math.floor(policy.compactionThreshold));
  assert.equal(policy.summaryWindowNeeded, 735);
});

test("policy refuses unusable model windows and missing bands", () => {
  for (const window of [0, -1, NaN, Infinity, -Infinity]) {
    assert.equal(derivePolicy(exampleBands, window), null);
  }
  const higherFloor: ContextWindowBand[] = [
    {
      fromContextTokens: 100,
      reserve: { fraction: 0.2, capTokens: 100 },
      keepRecentTokens: 10,
    },
  ];
  assert.equal(derivePolicy(higherFloor, 50), null);
  assert.equal(derivePolicy([], 1000), null);
});
