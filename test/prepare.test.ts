import assert from "node:assert/strict";
import test from "node:test";
import {
  buildSessionProjection,
  sessionEntryToContextMessages,
} from "@earendil-works/pi-coding-agent";
import type {
  ProjectedSessionEntry,
  SessionEntry,
} from "@earendil-works/pi-coding-agent";
import type {
  AssistantMessage,
  ToolCall,
  ToolResultMessage,
  Usage,
} from "@earendil-works/pi-ai";
import { prepareCompaction } from "../src/prepare.ts";
import type { AgentMessage } from "../src/prepare.ts";

const TIMESTAMP = "2026-01-01T00:00:00.000Z";

function base(id: string) {
  return { id, parentId: null, timestamp: TIMESTAMP };
}

function usage(totalTokens: number): Usage {
  return {
    input: totalTokens,
    output: 0,
    cacheRead: 0,
    cacheWrite: 0,
    totalTokens,
    cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
  };
}

function messageEntry(id: string, message: AgentMessage): SessionEntry {
  return { ...base(id), type: "message", message };
}

function userEntry(id: string, label: string, chars = 100): SessionEntry {
  return messageEntry(id, {
    role: "user",
    content: label.repeat(Math.ceil(chars / label.length)).slice(0, chars),
    timestamp: 1,
  });
}

function assistantEntry(
  id: string,
  label: string,
  options: {
    chars?: number;
    toolCalls?: ToolCall[];
    usage?: Usage;
    stopReason?: AssistantMessage["stopReason"];
  } = {},
): SessionEntry {
  const chars = options.chars ?? 100;
  const text = label.repeat(Math.ceil(chars / label.length)).slice(0, chars);
  return messageEntry(id, {
    role: "assistant",
    content: [
      { type: "text", text },
      ...(options.toolCalls ?? []),
    ],
    api: "openai-completions",
    provider: "fixture",
    model: "fixture-model",
    usage: options.usage ?? usage(0),
    stopReason: options.stopReason ?? "stop",
    timestamp: 2,
  });
}

function toolCall(id: string, name: string, args: ToolCall["arguments"]): ToolCall {
  return { type: "toolCall", id, name, arguments: args };
}

function toolResultEntry(
  id: string,
  text: string,
  nestedCalls?: ToolResultMessage["nestedCalls"],
): SessionEntry {
  return messageEntry(id, {
    role: "toolResult",
    toolCallId: `${id}-call`,
    toolName: "codemode",
    content: [{ type: "text", text }],
    nestedCalls,
    isError: false,
    timestamp: 3,
  });
}

function compactionEntry(
  id: string,
  summary: string,
  firstKeptEntryId: string,
  details?: unknown,
  fromHook?: boolean,
): SessionEntry {
  return {
    ...base(id),
    type: "compaction",
    summary,
    firstKeptEntryId,
    tokensBefore: 123,
    details,
    fromHook,
  };
}

function contextEditEntry(
  id: string,
  targetId: string,
  replacement: string,
): SessionEntry {
  return {
    ...base(id),
    type: "context_edit",
    targetId,
    replacement: { content: replacement },
  };
}

function labelEntry(id: string, targetId: string): SessionEntry {
  return { ...base(id), type: "label", targetId, label: undefined };
}

function projected(branch: readonly SessionEntry[]): ProjectedSessionEntry[] {
  return branch.map((sourceEntry) => ({
    sourceEntry,
    messages: sessionEntryToContextMessages(sourceEntry),
  }));
}

function chain<T extends SessionEntry>(entries: T[]): T[] {
  entries.forEach((entry, index) => {
    entry.parentId = index === 0 ? null : entries[index - 1].id;
  });
  return entries;
}

function textOf(message: AgentMessage): string {
  if (message.role === "user") {
    return typeof message.content === "string"
      ? message.content
      : message.content.map((block) => ("text" in block ? block.text : "")).join("");
  }
  if (message.role === "assistant") {
    return message.content
      .filter((block) => block.type === "text")
      .map((block) => block.text)
      .join("");
  }
  if (message.role === "toolResult") {
    return message.content
      .filter((block) => block.type === "text")
      .map((block) => block.text)
      .join("");
  }
  return "";
}

function labels(messages: readonly AgentMessage[]): string[] {
  return messages.map((message) => textOf(message).slice(0, 2));
}

test("cuts at the first eligible entry at or after the keep budget", () => {
  const branch = [
    userEntry("u1", "U1", 100),
    assistantEntry("a1", "A1", { chars: 100 }),
    userEntry("u2", "U2", 100),
    assistantEntry("a2", "A2", { chars: 100 }),
  ];

  const prepared = prepareCompaction({
    branch,
    projectedEntries: projected(branch),
    effectiveKeep: 50,
  });

  assert.equal(prepared?.firstKeptEntryId, "u2");
  assert.deepEqual(labels(prepared?.history ?? []), ["U1", "A1"]);
  assert.deepEqual(prepared?.turnPrefix, []);
});

test("keeps a tool-call/result pair together instead of starting on the result", () => {
  const call = toolCall("call-read", "read", { path: "kept.ts" });
  const branch = [
    userEntry("u0", "U0", 100),
    assistantEntry("a0", "A0", { chars: 100 }),
    userEntry("u1", "U1", 100),
    assistantEntry("a1", "A1", { chars: 40, toolCalls: [call] }),
    toolResultEntry("t1", "T".repeat(400)),
  ];

  const prepared = prepareCompaction({
    branch,
    projectedEntries: projected(branch),
    effectiveKeep: 110,
  });

  assert.equal(prepared?.firstKeptEntryId, "a1");
  assert.deepEqual(labels(prepared?.turnPrefix ?? []), ["U1"]);
  assert.deepEqual(labels(prepared?.history ?? []), ["U0", "A0"]);
});

test("returns a split-turn prefix and excludes the retained suffix", () => {
  const branch = [
    userEntry("u0", "U0", 100),
    assistantEntry("a0", "A0", { chars: 100 }),
    userEntry("u1", "U1", 100),
    assistantEntry("a1", "A1", { chars: 100 }),
    assistantEntry("a2", "A2", { chars: 100 }),
  ];

  const prepared = prepareCompaction({
    branch,
    projectedEntries: projected(branch),
    effectiveKeep: 50,
  });

  assert.equal(prepared?.firstKeptEntryId, "a1");
  assert.deepEqual(labels(prepared?.history ?? []), ["U0", "A0"]);
  assert.deepEqual(labels(prepared?.turnPrefix ?? []), ["U1"]);
});

test("uses the latest visible compaction, seeds native files, and ignores pre-compaction history", () => {
  const edited = "E".repeat(40);
  const branch = chain([
    userEntry("u0", "U0", 100),
    assistantEntry("a0", "A0", { chars: 100 }),
    compactionEntry("c0", "prior summary", "u1", {
      readFiles: ["seed-read.ts"],
      modifiedFiles: ["seed-modified.ts"],
    }),
    userEntry("u1", "U1", 100),
    assistantEntry("a1", "A1", { chars: 100, usage: usage(999) }),
    userEntry("u2", "U2", 100),
    assistantEntry("a2", "A2", { chars: 100 }),
    contextEditEntry("e1", "u2", edited),
  ]);

  const prepared = prepareCompaction({
    branch,
    projectedEntries: buildSessionProjection(branch).entries,
    effectiveKeep: 35,
  });

  assert.equal(prepared?.firstKeptEntryId, "u2");
  assert.equal(prepared?.previousSummary, "prior summary");
  assert.deepEqual(labels(prepared?.history ?? []), ["U1", "A1"]);
  assert.deepEqual(prepared?.details.readFiles, ["seed-read.ts"]);
  assert.deepEqual(prepared?.details.modifiedFiles, ["seed-modified.ts"]);
  // The edit after A1 invalidates A1's 999-token usage, so accounting is from
  // scratch: prior summary (4) + U1, A1, and A2 (25 each) + edited U2 (10).
  assert.equal(prepared?.tokensBefore, 89);
});

test("a later context edit invalidates stale assistant usage", () => {
  const branch = chain([
    userEntry("u1", "U1", 100),
    assistantEntry("a1", "A1", { chars: 100, usage: usage(1000) }),
    userEntry("u2", "U2", 100),
    assistantEntry("a2", "A2", { chars: 100 }),
    contextEditEntry("e1", "u2", "E".repeat(40)),
  ]);

  const prepared = prepareCompaction({
    branch,
    projectedEntries: buildSessionProjection(branch).entries,
    effectiveKeep: 35,
  });

  assert.equal(prepared?.firstKeptEntryId, "u2");
  assert.equal(prepared?.tokensBefore, 85);
});

test("extracts read, write, edit, and nested calls; modified paths are not also read", () => {
  const branch = [
    userEntry("u0", "U0", 100),
    assistantEntry("a0", "A0", {
      chars: 0,
      toolCalls: [
        toolCall("r1", "read", { path: "/tmp/a.txt" }),
        toolCall("r2", "read", { path: "/tmp/b.txt" }),
        toolCall("w1", "write", { path: "/tmp/c.txt" }),
        toolCall("e1", "edit", { path: "/tmp/a.txt" }),
        toolCall("b1", "bash", { command: "cat /tmp/ignored.txt" }),
      ],
    }),
    toolResultEntry("t0", "result", {
      calls: [
        { id: "n1", name: "read", arguments: { path: "/tmp/d.txt" }, status: "ok" },
        { id: "n2", name: "edit", arguments: { path: "/tmp/e.txt" }, status: "ok" },
      ],
      complete: true,
    }),
    userEntry("u1", "U1", 100),
    assistantEntry("a1", "A1", { chars: 100 }),
    userEntry("u2", "U2", 100),
    assistantEntry("a2", "A2", { chars: 100 }),
  ];

  const prepared = prepareCompaction({
    branch,
    projectedEntries: projected(branch),
    effectiveKeep: 50,
  });

  assert.deepEqual(prepared?.details, {
    kind: "pi-customized-compaction",
    version: 1,
    readFiles: ["/tmp/b.txt", "/tmp/d.txt"],
    modifiedFiles: ["/tmp/a.txt", "/tmp/c.txt", "/tmp/e.txt"],
  });
});

test("carries forward only validated self-marked hook details", () => {
  const branch = [
    userEntry("u0", "U0", 100),
    assistantEntry("a0", "A0", { chars: 100 }),
    compactionEntry(
      "c0",
      "our prior summary",
      "u1",
      {
        kind: "pi-customized-compaction",
        version: 1,
        readFiles: ["/tmp/ours-read.txt"],
        modifiedFiles: ["/tmp/ours-modified.txt"],
      },
      true,
    ),
    userEntry("u1", "U1", 100),
    assistantEntry("a1", "A1", { chars: 100 }),
    userEntry("u2", "U2", 100),
    assistantEntry("a2", "A2", { chars: 100 }),
  ];

  const prepared = prepareCompaction({
    branch,
    projectedEntries: projected(branch),
    effectiveKeep: 50,
  });

  assert.equal(prepared?.previousSummary, "our prior summary");
  assert.deepEqual(prepared?.details.readFiles, ["/tmp/ours-read.txt"]);
  assert.deepEqual(prepared?.details.modifiedFiles, ["/tmp/ours-modified.txt"]);
});

test("ignores arbitrary third-party hook details", () => {
  const branch = [
    userEntry("u0", "U0", 100),
    assistantEntry("a0", "A0", { chars: 100 }),
    compactionEntry(
      "c0",
      "their prior summary",
      "u1",
      { readFiles: ["/tmp/theirs.txt"], modifiedFiles: ["/tmp/theirs-mod.txt"] },
      true,
    ),
    userEntry("u1", "U1", 100),
    assistantEntry("a1", "A1", { chars: 100 }),
    userEntry("u2", "U2", 100),
    assistantEntry("a2", "A2", { chars: 100 }),
  ];

  const prepared = prepareCompaction({
    branch,
    projectedEntries: projected(branch),
    effectiveKeep: 50,
  });

  assert.deepEqual(prepared?.details.readFiles, []);
  assert.deepEqual(prepared?.details.modifiedFiles, []);
});

test("previews omissions on copies and advances over a closed omitted-assistant suffix", () => {
  const branch = [
    userEntry("u0", "U0", 100),
    assistantEntry("a0", "A0", { chars: 100 }),
    userEntry("u1", "U1", 100),
    assistantEntry("a-failed", "XX", {
      chars: 8,
      stopReason: "error",
      usage: usage(500),
    }),
    labelEntry("l1", "a-failed"),
  ];
  const projectedEntries = projected(branch);

  const prepared = prepareCompaction({
    branch,
    projectedEntries,
    effectiveKeep: 25,
    omitIds: new Set(["a-failed"]),
  });

  assert.equal(prepared?.firstKeptEntryId, "a-failed");
  assert.deepEqual(labels(prepared?.history ?? []), ["U0", "A0"]);
  assert.equal(projectedEntries[3].messages.length, 1);
  assert.equal(prepared?.tokensBefore, 75);
});

test("does not advance the cut when a suffix replacement targets an entry outside the omitted suffix", () => {
  const branch = [
    userEntry("u0", "U0", 100),
    assistantEntry("a0", "A0", { chars: 100 }),
    userEntry("u1", "U1", 100),
    assistantEntry("a-failed", "XX", { chars: 8, stopReason: "error" }),
    contextEditEntry("e1", "u0", "replacement"),
  ];

  const prepared = prepareCompaction({
    branch,
    projectedEntries: projected(branch),
    effectiveKeep: 25,
    omitIds: new Set(["a-failed"]),
  });

  assert.equal(prepared?.firstKeptEntryId, "u1");
});

test("finds no useful cut in a short history", () => {
  const branch = [userEntry("u1", "U1", 100), assistantEntry("a1", "A1")];

  const prepared = prepareCompaction({
    branch,
    projectedEntries: projected(branch),
    effectiveKeep: 1000,
  });

  assert.equal(prepared, null);
});

test("returns null when the visible compaction is the last entry", () => {
  const branch = [
    userEntry("u1", "U1", 100),
    compactionEntry("c0", "summary", "u1"),
  ];

  const prepared = prepareCompaction({
    branch,
    projectedEntries: projected(branch),
    effectiveKeep: 0,
  });

  assert.equal(prepared, null);
});

test("returns null when the raw branch ends with a compaction even if its kept tail projects after it", () => {
  const branch = chain([
    userEntry("u0", "U0", 100),
    assistantEntry("a0", "A0", { chars: 100 }),
    userEntry("u1", "U1", 100),
    assistantEntry("a1", "A1", { chars: 100 }),
    compactionEntry("c0", "summary", "u1"),
  ]);
  const projectedEntries = buildSessionProjection(branch).entries;

  assert.deepEqual(
    projectedEntries.map((entry) => entry.sourceEntry.id),
    ["c0", "u1", "a1"],
  );
  assert.equal(
    prepareCompaction({ branch, projectedEntries, effectiveKeep: 25 }),
    null,
  );
});

test("a later replacement makes an earlier null edit ineffective for omission accounting", () => {
  const nullEdit: SessionEntry = {
    ...base("e1"),
    type: "context_edit",
    targetId: "a0",
    replacement: null,
  };
  const branch = chain([
    userEntry("u0", "U0", 100),
    assistantEntry("a0", "A0", { chars: 100 }),
    nullEdit,
    contextEditEntry("e2", "a0", "E".repeat(100)),
    assistantEntry("a1", "A1", { chars: 100, usage: usage(999) }),
  ]);

  const prepared = prepareCompaction({
    branch,
    projectedEntries: buildSessionProjection(branch).entries,
    effectiveKeep: 0,
    omitIds: new Set(["a0"]),
  });

  assert.ok(prepared);
  assert.ok((prepared?.tokensBefore ?? 999) < 200);
});

test("excludes system messages from slices and counts the current system checkpoint once", () => {
  const system = messageEntry("s0", {
    role: "system",
    content: "S".repeat(40),
    timestamp: 0,
  });
  const branch = [
    system,
    userEntry("u0", "U0", 100),
    assistantEntry("a0", "A0", { chars: 100 }),
    userEntry("u1", "U1", 100),
    assistantEntry("a1", "A1", { chars: 100 }),
  ];

  const prepared = prepareCompaction({
    branch,
    projectedEntries: projected(branch),
    effectiveKeep: 50,
  });

  assert.deepEqual(labels(prepared?.history ?? []), ["U0", "A0"]);
  assert.equal(prepared?.tokensBefore, 110);
});

test("returns null rather than pointing at a preview-only entry", () => {
  const branch = [
    userEntry("u0", "U0", 100),
    assistantEntry("a0", "A0", { chars: 100 }),
    assistantEntry("a2", "A2", { chars: 100 }),
  ];
  const draft: SessionEntry = {
    ...base("draft-u2"),
    type: "custom_message",
    customType: "draft",
    content: "D".repeat(100),
    display: false,
  };
  const projectedEntries = [
    ...projected(branch).slice(0, 2),
    { sourceEntry: draft, messages: sessionEntryToContextMessages(draft) },
    projected(branch)[2],
  ];

  const prepared = prepareCompaction({
    branch,
    projectedEntries,
    effectiveKeep: 50,
  });

  assert.equal(prepared, null);
});
