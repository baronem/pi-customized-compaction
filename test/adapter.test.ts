import assert from "node:assert/strict";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";
import type {
  Api,
  AssistantMessage,
  Model,
  Usage,
} from "@earendil-works/pi-ai";
import { buildSessionProjection } from "@earendil-works/pi-coding-agent";
import type {
  ExtensionAPI,
  ExtensionContext,
  ProjectedSessionEntry,
  SessionEntry,
} from "@earendil-works/pi-coding-agent";
import {
  createCustomizedCompaction,
  isPendingRepairVisible,
  turnPolicyModel,
  type PendingRecoveryMarker,
} from "../index.ts";

const TIMESTAMP = "2026-01-01T00:00:00.000Z";

function usage(input: number): Usage {
  return {
    input,
    output: 0,
    cacheRead: 0,
    cacheWrite: 0,
    totalTokens: input,
    cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
  };
}

function model(overrides: Partial<Model<Api>> = {}): Model<Api> {
  return {
    id: "chat",
    name: "fixture chat",
    api: "openai-completions",
    provider: "fixture",
    baseUrl: "http://127.0.0.1:1",
    reasoning: false,
    input: ["text"],
    cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
    contextWindow: 1000,
    maxTokens: 64,
    ...overrides,
  };
}

function base(id: string) {
  return { id, parentId: null, timestamp: TIMESTAMP };
}

function chain<T extends SessionEntry>(entries: T[]): T[] {
  entries.forEach((entry, index) => {
    entry.parentId = index === 0 ? null : entries[index - 1].id;
  });
  return entries;
}

function userEntry(id: string, text: string): SessionEntry {
  return {
    ...base(id),
    type: "message",
    message: { role: "user", content: text, timestamp: 1 },
  };
}

function assistantEntry(id: string, text: string, extra: Partial<AssistantMessage> = {}): SessionEntry {
  return {
    ...base(id),
    type: "message",
    message: {
      role: "assistant",
      content: text ? [{ type: "text", text }] : [],
      api: "openai-completions",
      provider: "fixture",
      model: "chat",
      usage: usage(0),
      stopReason: "stop",
      timestamp: 2,
      ...extra,
    },
  };
}

function compactionEntry(
  id: string,
  summary: string,
  firstKeptEntryId: string,
  details?: unknown,
): SessionEntry {
  return {
    ...base(id),
    type: "compaction",
    summary,
    firstKeptEntryId,
    tokensBefore: 100,
    details,
  };
}

function responseText(text: string): AssistantMessage {
  return {
    role: "assistant",
    content: [{ type: "text", text }],
    api: "openai-completions",
    provider: "fixture",
    model: "chat",
    usage: usage(10),
    stopReason: "stop",
    timestamp: 3,
  };
}

function writePolicy(root: string): string {
  const configPath = join(root, "customized-compaction.json");
  writeFileSync(
    configPath,
    JSON.stringify({
      contextWindowBands: [
        {
          upToContextTokens: "infinite",
          compactAt: { fractionOfWindow: 0.8, maxUsedTokens: 800 },
          keepRecentTokens: 25,
        },
      ],
      summary: { model: "current" },
    }),
  );
  return configPath;
}

interface FakePiResult {
  run: (eventName: string, event: unknown, ctx: unknown) => Promise<any>;
  reports: string[];
  setAutoEnabled: (enabled: boolean) => void;
}

function setupAdapter(configPath: string): FakePiResult {
  const handlers = new Map<string, (event: unknown, ctx: unknown) => unknown>();
  const reports: string[] = [];
  let compactionEnabled = false;
  const fakePi = {
    on: (name: string, handler: (event: unknown, ctx: unknown) => unknown) => {
      handlers.set(name, handler);
      return () => handlers.delete(name);
    },
    getSettings: () => ({
      compaction: { enabled: compactionEnabled, keepRecentTokens: 0 },
    }),
    getThinkingLevel: () => "off",
  } as unknown as ExtensionAPI;
  createCustomizedCompaction({ configPath })(fakePi);
  return {
    run: async (name, event, ctx) => handlers.get(name)?.(event, ctx),
    reports,
    setAutoEnabled: (enabled) => {
      compactionEnabled = enabled;
    },
  };
}

function adapterContext(
  branch: SessionEntry[],
  reports: string[],
  options: {
    onRequest?: () => Promise<AssistantMessage>;
  } = {},
): ExtensionContext {
  const fixtureModel = model();
  return {
    mode: "tui",
    ui: { notify: (message: string) => reports.push(message) },
    model: fixtureModel,
    thinkingLevel: "off",
    signal: new AbortController().signal,
    sessionManager: {
      getSessionId: () => "session-1",
      getBranch: () => branch,
    },
    modelRegistry: {
      find: (provider: string, id: string) =>
        provider === "fixture" && id === "chat" ? fixtureModel : undefined,
      streamSimple: () => ({
        result: options.onRequest ?? (async () => responseText("TEST_SUMMARY")),
      }),
    },
  } as unknown as ExtensionContext;
}

function overflowBranch(): SessionEntry[] {
  return chain([
    userEntry("u0", "U".repeat(100)),
    assistantEntry("a0", "A".repeat(100)),
    userEntry("u2", "V".repeat(100)),
    assistantEntry("a-failed", "F".repeat(8), {
      stopReason: "error",
      errorMessage: "context_length_exceeded",
    }),
  ]);
}

function overflowEvent(branch: SessionEntry[], entries: any[] = []): any {
  return {
    type: "turn_end",
    turnIndex: 0,
    message: (branch.at(-1) as Extract<SessionEntry, { type: "message" }>).message,
    toolResults: [],
    messageEntryId: "a-failed",
    toolResultEntryIds: [],
    outcome: "error",
    entries,
    continue: false,
    context: {
      contextEntries: buildSessionProjection(branch).entries,
      contextMessages: [],
      llmMessages: [],
      pendingMessages: [],
      canContinue: true,
    },
  };
}

test("overflow adapter accepts a persisted omitted assistant as firstKeptEntryId", async () => {
  const root = mkdtempSync(join(tmpdir(), "pi-customized-compaction-adapter-"));
  try {
    const configPath = writePolicy(root);
    const adapter = setupAdapter(configPath);
    const branch = overflowBranch();
    const ctx = adapterContext(branch, adapter.reports);
    await adapter.run("session_start", {}, ctx);

    const result = await adapter.run("turn_end", overflowEvent(branch), ctx);

    assert.ok(result);
    assert.equal(result.continue, undefined);
    const entries = result.entries as any[];
    assert.equal(entries.length, 2);
    assert.deepEqual(entries[0], {
      type: "context_edit",
      targetId: "a-failed",
      replacement: null,
    });
    assert.equal(entries[1].type, "compaction");
    assert.equal(entries[1].firstKeptEntryId, "a-failed");
    assert.match(entries[1].summary, /TEST_SUMMARY/);
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

test("overflow omission dedup considers the latest matching prior draft", async () => {
  const root = mkdtempSync(join(tmpdir(), "pi-customized-compaction-adapter-"));
  try {
    const configPath = writePolicy(root);
    const adapter = setupAdapter(configPath);
    const branch = overflowBranch();
    const ctx = adapterContext(branch, adapter.reports);
    await adapter.run("session_start", {}, ctx);

    const priorDrafts = [
      { type: "context_edit", targetId: "a-failed", replacement: null },
      {
        type: "context_edit",
        targetId: "a-failed",
        replacement: { content: "replacement" },
      },
    ];
    const result = await adapter.run(
      "turn_end",
      overflowEvent(branch, priorDrafts),
      ctx,
    );

    assert.ok(result);
    const entries = result.entries as any[];
    assert.equal(entries.length, 4);
    assert.deepEqual(entries[2], {
      type: "context_edit",
      targetId: "a-failed",
      replacement: null,
    });
    assert.equal(entries[3].type, "compaction");
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

test("overflow adapter rechecks native auto being disabled after awaited summary", async () => {
  const root = mkdtempSync(join(tmpdir(), "pi-customized-compaction-adapter-"));
  try {
    const configPath = writePolicy(root);
    const adapter = setupAdapter(configPath);
    const branch = overflowBranch();
    let releaseSummary!: (message: AssistantMessage) => void;
    let markStarted!: () => void;
    let requests = 0;
    const started = new Promise<void>((resolve) => {
      markStarted = resolve;
    });
    const ctx = adapterContext(branch, adapter.reports, {
      onRequest: () => {
        requests++;
        if (requests === 1) {
          return new Promise<AssistantMessage>((resolve) => {
            releaseSummary = resolve;
            markStarted();
          });
        }
        return Promise.resolve(responseText("TEST_SUMMARY"));
      },
    });
    await adapter.run("session_start", {}, ctx);

    const pending = adapter.run("turn_end", overflowEvent(branch), ctx);
    await started;
    adapter.setAutoEnabled(true);
    releaseSummary(responseText("TEST_SUMMARY"));

    assert.equal(await pending, undefined);
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

function pendingRepairBranch(options: { replacementDetails?: unknown; foreign?: boolean; replacementEdit?: boolean } = {}): SessionEntry[] {
  const failed = assistantEntry("a-failed", "F".repeat(8), {
    stopReason: "error",
    errorMessage: "context_length_exceeded",
  });
  const omission: SessionEntry = {
    ...base("e1"),
    type: "context_edit",
    targetId: "a-failed",
    replacement: null,
  };
  const entries: SessionEntry[] = [
    userEntry("u0", "U".repeat(100)),
    failed,
    omission,
  ];
  if (options.replacementEdit) {
    entries.push({
      ...base("e2"),
      type: "context_edit",
      targetId: "a-failed",
      replacement: { content: "replacement" },
    });
  }
  entries.push(
    compactionEntry(
      "c-own",
      "OWN_SUMMARY",
      "a-failed",
      options.replacementDetails ?? {
        kind: "pi-customized-compaction",
        version: 1,
        readFiles: [],
        modifiedFiles: [],
      },
    ),
  );
  if (options.foreign) {
    entries.push(compactionEntry("c-foreign", "FOREIGN_SUMMARY", "a-failed"));
  }
  return chain(entries);
}

const pendingRepair: PendingRecoveryMarker = {
  kind: "pending",
  failedEntryId: "a-failed",
  firstKeptEntryId: "a-failed",
  summary: "OWN_SUMMARY",
};

test("pending repair visibility requires the committed omission and our visible compaction", () => {
  const branch = pendingRepairBranch();
  const projected: ProjectedSessionEntry[] = buildSessionProjection(branch).entries;
  assert.equal(isPendingRepairVisible(branch, pendingRepair, projected), true);

  const replacedBranch = pendingRepairBranch({ replacementEdit: true });
  const replacedProjection: ProjectedSessionEntry[] = buildSessionProjection(replacedBranch).entries;
  assert.equal(isPendingRepairVisible(replacedBranch, pendingRepair, replacedProjection), false);
});

test("pending repair visibility rejects a foreign replacement or wrong marker identity", () => {
  const foreignBranch = pendingRepairBranch({ foreign: true });
  const foreignProjection: ProjectedSessionEntry[] = buildSessionProjection(foreignBranch).entries;
  assert.equal(isPendingRepairVisible(foreignBranch, pendingRepair, foreignProjection), false);

  const wrongMarkerBranch = pendingRepairBranch({
    replacementDetails: {
      kind: "something-else",
      version: 1,
      readFiles: [],
      modifiedFiles: [],
    },
  });
  const wrongMarkerProjection: ProjectedSessionEntry[] = buildSessionProjection(wrongMarkerBranch).entries;
  assert.equal(isPendingRepairVisible(wrongMarkerBranch, pendingRepair, wrongMarkerProjection), false);

  const wrongIdentityBranch = pendingRepairBranch();
  const wrongIdentityProjection: ProjectedSessionEntry[] = buildSessionProjection(wrongIdentityBranch).entries;
  assert.equal(
    isPendingRepairVisible(
      wrongIdentityBranch,
      { ...pendingRepair, summary: "OTHER_SUMMARY" },
      wrongIdentityProjection,
    ),
    false,
  );
});

test("turn policy model uses the dispatched physical pair for a virtual selection", () => {
  const selected = model({
    api: "pi-virtual",
    provider: "router",
    id: "auto",
    contextWindow: 1000,
  });
  const physical = model({
    provider: "openrouter",
    id: "anthropic/claude",
    contextWindow: 500000,
  });
  const alias = model({
    provider: "openrouter",
    id: "alias",
    contextWindow: 200000,
  });
  const wrongProviderAlias = model({
    provider: "anthropic",
    id: "alias",
    contextWindow: 200000,
  });
  const registry = {
    find: (provider: string, id: string) => {
      if (provider === "openrouter" && id === "anthropic/claude") return physical;
      if (provider === "openrouter" && id === "alias") return alias;
      if (provider === "anthropic" && id === "alias") return wrongProviderAlias;
      return undefined;
    },
  };

  assert.equal(
    turnPolicyModel(registry, selected, {
      provider: "openrouter",
      model: "anthropic/claude",
      responseModel: "alias",
    }),
    physical,
  );

  assert.equal(
    turnPolicyModel(
      { find: (provider: string, id: string) => (provider === "anthropic" && id === "claude" ? physical : undefined) },
      selected,
      { provider: "openrouter", model: "anthropic/claude" },
    ),
    selected,
  );
});

test("turn policy model uses selected metadata for a physical model and exact alias fallback for virtual", () => {
  const selected = model({ provider: "p", id: "same", contextWindow: 777 });
  const registry = {
    find: (provider: string, id: string) =>
      provider === "p" && id === "same" ? model({ provider: "p", id: "same", contextWindow: 9999 }) : undefined,
  };
  assert.equal(
    turnPolicyModel(registry, selected, { provider: "p", model: "same" }),
    selected,
  );

  const virtual = model({
    api: "pi-virtual",
    provider: "router",
    id: "auto",
    contextWindow: 1000,
  });
  const alias = model({ provider: "p", id: "alias", contextWindow: 2000 });
  const wrongAlias = model({ provider: "vendor", id: "alias", contextWindow: 3000 });
  const aliasRegistry = {
    find: (provider: string, id: string) => {
      if (provider === "p" && id === "alias") return alias;
      if (provider === "vendor" && id === "alias") return wrongAlias;
      return undefined;
    },
  };
  assert.equal(
    turnPolicyModel(aliasRegistry, virtual, {
      provider: "p",
      model: "missing",
      responseModel: "alias",
    }),
    alias,
  );
  assert.equal(
    turnPolicyModel(aliasRegistry, virtual, {
      provider: "p",
      model: "missing",
      responseModel: "vendor/alias",
    }),
    virtual,
  );

  const virtualLookup = model({
    api: "pi-virtual",
    provider: "p",
    id: "other-virtual",
    contextWindow: 9000,
  });
  const onlyVirtualRegistry = {
    find: (provider: string, id: string) =>
      provider === "p" && id === "missing" ? virtualLookup : undefined,
  };
  assert.equal(
    turnPolicyModel(onlyVirtualRegistry, virtual, {
      provider: "p",
      model: "missing",
    }),
    virtual,
  );

  const unusableVirtual = model({
    api: "pi-virtual",
    provider: "router",
    id: "auto",
    contextWindow: 0,
  });
  assert.equal(
    turnPolicyModel(aliasRegistry, unusableVirtual, {
      provider: "p",
      model: "missing",
    }),
    undefined,
  );
});

test("turn policy model ignores a prior reply model after a mid-run switch to a physical selection", () => {
  const selected = model({
    provider: "fixture",
    id: "selected",
    contextWindow: 20_000,
  });
  const priorReplyModel = model({
    provider: "fixture",
    id: "prior",
    contextWindow: 1_000_000,
  });
  let registryLookups = 0;
  const registry = {
    find: (provider: string, id: string) => {
      registryLookups++;
      if (provider === "fixture" && id === "prior") return priorReplyModel;
      return undefined;
    },
  };

  assert.equal(
    turnPolicyModel(registry, selected, {
      provider: "fixture",
      model: "prior",
      responseModel: "prior-alias",
    }),
    selected,
  );
  assert.equal(registryLookups, 0);

  const unusableSelected = model({
    provider: "fixture",
    id: "selected",
    contextWindow: 0,
  });
  assert.equal(
    turnPolicyModel(registry, unusableSelected, {
      provider: "fixture",
      model: "prior",
    }),
    undefined,
  );
  assert.equal(registryLookups, 0);

  assert.equal(
    turnPolicyModel(registry, undefined, {
      provider: "fixture",
      model: "prior",
    }),
    undefined,
  );
  assert.equal(registryLookups, 0);
});
