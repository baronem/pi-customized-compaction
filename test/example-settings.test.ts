import assert from "node:assert/strict";
import {
  chmod,
  mkdir,
  mkdtemp,
  readFile,
  readdir,
  rm,
  writeFile,
} from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";
import type { ExtensionAPI, ExtensionContext } from "@earendil-works/pi-coding-agent";
import { createCustomizedCompaction } from "../index.ts";
import { ensureExampleSettings, exampleSettingsPath } from "../src/config.ts";

const EXPECTED_EXAMPLE = {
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
    {
      fromContextTokens: 500000,
      reserve: { fraction: 0.5, capTokens: 600000 },
      keepRecentTokens: 50000,
    },
  ],
  summary: { model: "current" },
};

function setupAdapter(configPath: string) {
  const handlers = new Map<string, (event: unknown, ctx: unknown) => unknown>();
  const reports: string[] = [];
  const fakePi = {
    on: (name: string, handler: (event: unknown, ctx: unknown) => unknown) => {
      handlers.set(name, handler);
      return () => handlers.delete(name);
    },
    getSettings: () => ({
      compaction: { enabled: false, keepRecentTokens: 0 },
    }),
    getThinkingLevel: () => "off",
  } as unknown as ExtensionAPI;
  createCustomizedCompaction({ configPath })(fakePi);
  return {
    reports,
    run: (name: string, event: unknown, ctx: unknown) => handlers.get(name)?.(event, ctx),
  };
}

function sessionContext(reports: string[]): ExtensionContext {
  return {
    mode: "tui",
    ui: { notify: (message: string) => reports.push(message) },
    model: { provider: "fixture", id: "chat", contextWindow: 1000, reasoning: false },
    thinkingLevel: "off",
    signal: new AbortController().signal,
    sessionManager: {
      getSessionId: () => "example-settings-session",
      getBranch: () => [],
    },
    modelRegistry: { find: () => undefined },
  } as unknown as ExtensionContext;
}

test("session_start creates only the example settings and never treats it as active policy", async () => {
  const root = await mkdtemp(join(tmpdir(), "pi-compaction-example-"));
  try {
    const directory = join(root, "pi-customized-compaction");
    const configPath = join(directory, "settings.json");
    const examplePath = join(directory, "settings.example.json");
    const adapter = setupAdapter(configPath);
    const ctx = sessionContext(adapter.reports);

    await adapter.run("session_start", {}, ctx);

    assert.deepEqual(await readdir(directory), ["settings.example.json"]);
    const parsed = JSON.parse(await readFile(examplePath, "utf8"));
    assert.deepEqual(parsed, EXPECTED_EXAMPLE);

    assert.equal(adapter.reports.length, 1);
    assert.match(adapter.reports[0], /Unable to read customized compaction config/);
    assert.ok(adapter.reports[0].includes(configPath));
    assert.match(adapter.reports[0], /file not found/);
    assert.ok(adapter.reports[0].includes(examplePath));
    assert.match(adapter.reports[0], /Copy .*settings\.example\.json.*settings\.json.*edit.*\/reload/);

    const manual = await adapter.run(
      "session_before_compact",
      { reason: "manual", branchEntries: [], signal: new AbortController().signal },
      ctx,
    );
    assert.deepEqual(manual, { cancel: true });
    assert.match(adapter.reports.at(-1) ?? "", /Customized compaction unavailable/);
  } finally {
    await rm(root, { recursive: true, force: true });
  }
});

test("an existing settings.example.json survives unchanged while active settings load", async () => {
  const root = await mkdtemp(join(tmpdir(), "pi-compaction-example-"));
  try {
    const directory = join(root, "pi-customized-compaction");
    const configPath = join(directory, "settings.json");
    const examplePath = join(directory, "settings.example.json");
    await mkdir(directory, { recursive: true });
    await writeFile(configPath, JSON.stringify(EXPECTED_EXAMPLE));
    await writeFile(examplePath, "EXISTING_EXAMPLE_SENTINEL\n");
    const adapter = setupAdapter(configPath);

    await adapter.run("session_start", {}, sessionContext(adapter.reports));

    assert.equal(await readFile(examplePath, "utf8"), "EXISTING_EXAMPLE_SENTINEL\n");
    assert.deepEqual(adapter.reports, []);
    assert.deepEqual(await readdir(directory).then((files) => files.sort()), [
      "settings.example.json",
      "settings.json",
    ]);
    const ensured = await ensureExampleSettings(configPath);
    assert.equal(ensured.path, exampleSettingsPath(configPath));
    assert.equal(ensured.created, false);
    assert.equal(ensured.existing, true);
    assert.equal(ensured.error, undefined);
  } finally {
    await rm(root, { recursive: true, force: true });
  }
});

test(
  "example write failure is reported separately without blocking readable active settings",
  { skip: process.getuid?.() === 0 },
  async () => {
    const root = await mkdtemp(join(tmpdir(), "pi-compaction-example-"));
    const directory = join(root, "pi-customized-compaction");
    const configPath = join(directory, "settings.json");
    try {
      await mkdir(directory, { recursive: true });
      await writeFile(configPath, JSON.stringify(EXPECTED_EXAMPLE));
      await chmod(directory, 0o500);
      const adapter = setupAdapter(configPath);
      const ctx = sessionContext(adapter.reports);

      await adapter.run("session_start", {}, ctx);

      assert.equal(adapter.reports.length, 1);
      assert.match(adapter.reports[0], /Could not create example customized compaction settings/);
      assert.match(adapter.reports[0], /settings\.example\.json/);
      assert.doesNotMatch(adapter.reports[0], /config error/i);

      const manual = await adapter.run(
        "session_before_compact",
        { reason: "manual", branchEntries: [], signal: new AbortController().signal },
        ctx,
      );
      assert.deepEqual(manual, { cancel: true });
      assert.match(adapter.reports.at(-1) ?? "", /no history outside/);
      assert.doesNotMatch(adapter.reports.at(-1) ?? "", /unavailable|config error/i);
    } finally {
      await chmod(directory, 0o700).catch(() => undefined);
      await rm(root, { recursive: true, force: true });
    }
  },
);
