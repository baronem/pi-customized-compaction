import assert from "node:assert/strict";
import { mkdtemp, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";
import {
  createSummaryFailureLogger,
  summaryFailureLogPath,
} from "../src/error-log.ts";
import type { SummaryFailureLogEntry } from "../src/summarize.ts";

const entry: SummaryFailureLogEntry = {
  timestamp: "2026-12-30T00:00:00.000Z",
  model: "test/cheap",
  thinkingLevel: "low",
  cause: "provider temporarily unavailable (HTTP 503)",
  status: 503,
  providerCode: "provider_unavailable",
  requestId: "req_123",
};

test("summary failure logger appends one JSON line beside the config", async () => {
  const root = await mkdtemp(join(tmpdir(), "pi-customized-compaction-log-"));
  try {
    const configPath = join(root, "settings.json");
    const logPath = summaryFailureLogPath(configPath);
    assert.equal(logPath, join(root, "errors.jsonl"));

    const logger = createSummaryFailureLogger(logPath);
    await logger(entry);
    await logger({ ...entry, cause: "provider request failed" });

    const text = await readFile(logPath, "utf8");
    const lines = text
      .split("\n")
      .filter((line) => line.length > 0)
      .map((line) => JSON.parse(line) as SummaryFailureLogEntry);
    assert.equal(lines.length, 2);
    assert.deepEqual(lines[0], entry);
    assert.equal(lines[1]?.cause, "provider request failed");
  } finally {
    await rm(root, { recursive: true, force: true });
  }
});

test("summary failure logger swallows filesystem failures", async () => {
  const root = await mkdtemp(join(tmpdir(), "pi-customized-compaction-log-"));
  try {
    const logger = createSummaryFailureLogger(root);
    await assert.doesNotReject(() => logger(entry));
  } finally {
    await rm(root, { recursive: true, force: true });
  }
});
