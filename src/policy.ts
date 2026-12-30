import type { ContextWindowBand } from "./config.ts";

export interface CompactionPolicy {
  compactionThreshold: number;
  effectiveKeep: number;
  summaryWindowNeeded: number;
}

/**
 * Select the first band whose ceiling covers the model window and derive the
 * numeric trigger, retention, and summary capacity requirement.
 *
 * The threshold compares **used** context against three limits, earliest wins:
 * the configured fraction of the window, the configured maximum used tokens,
 * and a built-in 90%-of-window backstop. There is no lower floor: a small
 * `maxUsedTokens` is a true cap.
 */
export function derivePolicy(
  bands: readonly ContextWindowBand[],
  window: number,
): CompactionPolicy | null {
  if (!Number.isFinite(window) || window <= 0 || bands.length === 0) {
    return null;
  }

  const selected = bands.find(
    (band) => band.upToContextTokens === "infinite" || window <= band.upToContextTokens,
  );
  if (!selected) return null;

  const compactionThreshold = Math.min(
    window * selected.compactAt.fractionOfWindow,
    selected.compactAt.maxUsedTokens,
    0.9 * window,
  );
  const effectiveKeep = Math.min(selected.keepRecentTokens, Math.floor(0.5 * window));
  // 1.10 in decimal: multiply before dividing so exact decimal results do not
  // gain a spurious token from binary floating-point representation (e.g. 1.1).
  const summaryWindowNeeded = Math.ceil(
    (Math.max(0, compactionThreshold - effectiveKeep) * 11) / 10,
  );

  return {
    compactionThreshold,
    effectiveKeep,
    summaryWindowNeeded,
  };
}
