import type { ContextWindowBand } from "./config.ts";

export interface CompactionPolicy {
  effectiveReserve: number;
  compactionThreshold: number;
  effectiveKeep: number;
  summaryWindowNeeded: number;
}

/**
 * Select the highest band whose floor fits the model window and derive the
 * numeric trigger, retention, and summary capacity requirement.
 */
export function derivePolicy(
  bands: readonly ContextWindowBand[],
  window: number,
): CompactionPolicy | null {
  if (!Number.isFinite(window) || window <= 0 || bands.length === 0) {
    return null;
  }

  let selected = bands[0];
  let found = false;
  for (const band of bands) {
    if (band.fromContextTokens <= window) {
      selected = band;
      found = true;
    }
  }
  if (!found) return null;

  const requestedReserve = Math.min(
    window * selected.reserve.fraction,
    selected.reserve.capTokens,
  );
  const effectiveReserve = Math.min(
    Math.max(requestedReserve, 0.10 * window),
    0.90 * window,
  );
  const compactionThreshold = window - effectiveReserve;
  const effectiveKeep = Math.min(selected.keepRecentTokens, Math.floor(0.50 * window));
  // 1.10 in decimal: multiply before dividing so exact decimal results do not
  // gain a spurious token from binary floating-point representation (e.g. 1.1).
  const summaryWindowNeeded = Math.ceil(
    (Math.max(0, compactionThreshold - effectiveKeep) * 11) / 10,
  );

  return {
    effectiveReserve,
    compactionThreshold,
    effectiveKeep,
    summaryWindowNeeded,
  };
}
