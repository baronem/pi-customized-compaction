import { appendFile } from "node:fs/promises";
import { dirname, join } from "node:path";
import type { SummaryFailureLogEntry } from "./summarize.ts";

export const SUMMARY_FAILURES_FILENAME = "errors.jsonl";

/** JSONL log written beside the active extension policy file. */
export function summaryFailureLogPath(configPath: string): string {
  return join(dirname(configPath), SUMMARY_FAILURES_FILENAME);
}

/**
 * Create a best-effort logger for failed summary attempts. Entries must
 * already be sanitized by the caller; this appends one JSON line and never
 * rejects, so a filesystem failure cannot affect compaction or fallback.
 */
export function createSummaryFailureLogger(
  path: string,
): (entry: SummaryFailureLogEntry) => Promise<void> {
  return async (entry) => {
    try {
      await appendFile(path, `${JSON.stringify(entry)}\n`, {
        encoding: "utf8",
        flag: "a",
      });
    } catch {
      // Best effort only: diagnostics must not break the main operation.
    }
  };
}
