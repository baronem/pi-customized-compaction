import test from "node:test";
import assert from "node:assert/strict";
import type {
  Api,
  AssistantMessage,
  Context,
  Model,
  ModelThinkingLevel,
  Usage,
} from "@earendil-works/pi-ai";
import type { PreparedCompaction } from "../src/prepare.ts";
import {
  formatFileTags,
  sanitizeFailureCause,
  summarizeCompaction,
  type SummarizationRequest,
  type SummarizationRequestOptions,
  type SummarizationSelection,
  type SummarizeCompactionInput,
  type SummaryFailureLogEntry,
} from "../src/summarize.ts";
import { SUMMARY_SYSTEM_PROMPT } from "../src/prompts.ts";

function makeModel(
  provider: string,
  id: string,
  contextWindow: number,
  reasoning = true,
): Model<Api> {
  return {
    id,
    name: id,
    provider,
    api: "openai-completions",
    baseUrl: "http://127.0.0.1:1",
    input: ["text"],
    reasoning,
    contextWindow,
    maxTokens: 64,
    cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
  } as Model<Api>;
}

function makeUsage(overrides: Partial<Usage> = {}): Usage {
  return {
    input: 10,
    output: 5,
    cacheRead: 2,
    cacheWrite: 3,
    totalTokens: 20,
    cost: {
      input: 0.01,
      output: 0.02,
      cacheRead: 0.003,
      cacheWrite: 0.004,
      total: 0.037,
    },
    ...overrides,
  };
}

function assistantResponse(
  model: Model<Api>,
  content: AssistantMessage["content"],
  overrides: Partial<AssistantMessage> = {},
): AssistantMessage {
  return {
    role: "assistant",
    content,
    api: model.api,
    provider: model.provider,
    model: model.id,
    usage: makeUsage(),
    stopReason: "stop",
    timestamp: 10,
    ...overrides,
  } as AssistantMessage;
}

function textResponse(
  model: Model<Api>,
  text: string,
  usage?: Usage,
): AssistantMessage {
  return assistantResponse(
    model,
    [{ type: "text", text }],
    usage ? { usage } : {},
  );
}

function userMessage(
  text: string,
): PreparedCompaction["history"][number] {
  return {
    role: "user",
    content: text,
    timestamp: 1,
  } as unknown as PreparedCompaction["history"][number];
}

function makePrepared(
  overrides: Partial<PreparedCompaction> = {},
): PreparedCompaction {
  return {
    firstKeptEntryId: "entry-keep",
    tokensBefore: 1234,
    history: [userMessage("OLDER_HISTORY_MARKER")],
    turnPrefix: [],
    details: {
      kind: "pi-customized-compaction",
      version: 1,
      readFiles: ["src/a.ts", "src/z.ts"],
      modifiedFiles: ["src/b.ts"],
    },
    ...overrides,
  };
}

interface CapturedCall {
  model: Model<Api>;
  context: Context;
  options: SummarizationRequestOptions;
  prompt: string;
}

type Responder = (
  callIndex: number,
  model: Model<Api>,
  context: Context,
  options: SummarizationRequestOptions,
) => Promise<AssistantMessage> | AssistantMessage;

function promptOf(context: Context): string {
  const message = context.messages[0];
  if (message.role !== "user") return "";
  if (typeof message.content === "string") return message.content;
  return message.content
    .map((block) => (block.type === "text" ? block.text : ""))
    .join("");
}

function harness(responder: Responder) {
  const calls: CapturedCall[] = [];
  const notifications: string[] = [];
  const events: string[] = [];
  const request: SummarizationRequest = async (model, context, options) => {
    const callIndex = calls.length;
    const prompt = promptOf(context);
    calls.push({ model, context, options, prompt });
    events.push(
      `request:${model.provider}/${model.id}@${options.reasoning ?? "off"}`,
    );
    const response = await responder(callIndex, model, context, options);
    return response;
  };
  const notify = (message: string) => {
    notifications.push(message);
    events.push(`notify:${message}`);
  };
  return { request, notify, calls, notifications, events };
}

function inputFor(
  prepared: PreparedCompaction,
  current: SummarizationSelection,
  harnessed: ReturnType<typeof harness>,
  overrides: Partial<SummarizeCompactionInput> = {},
): SummarizeCompactionInput {
  return {
    prepared,
    current,
    summaryWindowNeeded: 400000,
    request: harnessed.request,
    notify: harnessed.notify,
    ...overrides,
  };
}

test("current-model success uses captured selection, no fallback notice, and code-owned tags", async () => {
  const currentModel = makeModel("test", "large", 1000000, true);
  const current: SummarizationSelection = {
    model: currentModel,
    level: "high",
  };
  const usage = makeUsage({ input: 111, output: 22, totalTokens: 133 });
  const prepared = makePrepared();
  const fake = harness((_index, model) =>
    textResponse(model, "## Goal\nModel-written summary.", usage),
  );

  const result = await summarizeCompaction(
    inputFor(prepared, current, fake, { summaryWindowNeeded: 385000 }),
  );

  assert.ok(result);
  assert.equal(result.firstKeptEntryId, "entry-keep");
  assert.equal(result.tokensBefore, 1234);
  assert.equal(result.details, prepared.details);
  assert.equal(
    result.summary,
    `## Goal\nModel-written summary.${formatFileTags(
      ["src/a.ts", "src/z.ts"],
      ["src/b.ts"],
    )}`,
  );
  assert.equal(
    result.summary.endsWith(
      "\n\n<read-files>\nsrc/a.ts\nsrc/z.ts\n</read-files>\n\n<modified-files>\nsrc/b.ts\n</modified-files>",
    ),
    true,
  );
  assert.deepEqual(result.usage, usage);

  assert.equal(fake.calls.length, 1);
  const call = fake.calls[0];
  assert.equal(call.model, currentModel);
  assert.equal(call.context.systemPrompt, SUMMARY_SYSTEM_PROMPT);
  assert.equal(call.context.messages.length, 1);
  assert.equal(Object.hasOwn(call.context, "tools"), false);
  assert.equal(call.prompt.startsWith("<conversation>\n"), true);
  assert.ok(call.prompt.includes("OLDER_HISTORY_MARKER"));
  assert.equal(call.options.cacheRetention, "none");
  assert.match(
    call.options.sessionId,
    /^[0-9a-f]{8}-[0-9a-f]{4}-7[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/i,
  );
  assert.equal(call.options.reasoning, "high");
  assert.equal(call.options.signal, undefined);
  assert.deepEqual(fake.notifications, []);
  assert.equal(fake.events.length, 1);
});

test("dedicated success uses dedicated model and level without fallback notice", async () => {
  const dedicatedModel = makeModel("test", "cheap", 500000, true);
  const currentModel = makeModel("test", "large", 1000000, true);
  const fake = harness((_index, model) =>
    assistantResponse(model, [
      { type: "thinking", thinking: "Hidden reasoning" },
      { type: "text", text: "First report line" },
      { type: "text", text: "   " },
      { type: "text", text: "Second report line" },
    ]),
  );
  const prepared = makePrepared({
    details: {
      kind: "pi-customized-compaction",
      version: 1,
      readFiles: [],
      modifiedFiles: [],
    },
  });

  const result = await summarizeCompaction(
    inputFor(
      prepared,
      { model: currentModel, level: "high" },
      fake,
      {
        dedicated: { model: dedicatedModel, level: "low" },
        summaryWindowNeeded: 385000,
      },
    ),
  );

  assert.ok(result);
  assert.equal(result.summary, "First report line\nSecond report line");
  assert.equal(fake.calls.length, 1);
  assert.equal(fake.calls[0].model, dedicatedModel);
  assert.equal(fake.calls[0].options.reasoning, "low");
  assert.deepEqual(fake.notifications, []);
});

test("capacity skip makes no dedicated call and notifies before current dispatch", async () => {
  const dedicatedModel = makeModel("test", "cheap", 200000, true);
  const currentModel = makeModel("test", "large", 400000, true);
  const prepared = makePrepared();
  const fake = harness((_index, model) =>
    textResponse(model, "Current model summary"),
  );

  const result = await summarizeCompaction(
    inputFor(
      prepared,
      { model: currentModel, level: "high" },
      fake,
      {
        dedicated: { model: dedicatedModel, level: "low" },
        summaryWindowNeeded: 385000,
      },
    ),
  );

  assert.ok(result);
  const capacityNotice =
    "Compaction: test/cheap has a 200k window; the estimated requirement is 385k. Falling back to the current model, test/large.";
  assert.deepEqual(fake.notifications, [capacityNotice]);
  assert.deepEqual(fake.events, [
    `notify:${capacityNotice}`,
    "request:test/large@high",
  ]);
  assert.equal(fake.calls.length, 1);
  assert.equal(fake.calls[0].model, currentModel);
  assert.equal(fake.calls[0].options.reasoning, "high");
  assert.ok(fake.calls[0].prompt.startsWith("<conversation>\n"));
});

test("dedicated capacity exactly equal to requirement passes without notification", async () => {
  const dedicatedModel = makeModel("test", "cheap", 385000, true);
  const currentModel = makeModel("test", "large", 800000, true);
  const fake = harness((_index, model) =>
    textResponse(model, "Exact-fit summary"),
  );

  const result = await summarizeCompaction(
    inputFor(
      makePrepared(),
      { model: currentModel, level: "high" },
      fake,
      {
        dedicated: { model: dedicatedModel, level: "low" },
        summaryWindowNeeded: 385000,
      },
    ),
  );

  assert.ok(result);
  assert.equal(fake.calls.length, 1);
  assert.equal(fake.calls[0].model, dedicatedModel);
  assert.equal(fake.calls[0].options.reasoning, "low");
  assert.deepEqual(fake.notifications, []);
});

test("dedicated provider failure notifies with classified cause before current dispatch", async () => {
  const dedicatedModel = makeModel("test", "cheap", 500000, true);
  const currentModel = makeModel("test", "large", 1000000, true);
  const fake = harness((callIndex, model, _context) => {
    if (callIndex === 0) {
      throw Object.assign(
        new Error(
          "upstream exploded Authorization: Bearer super-secret-token api_key=sk-live-secret <conversation>OLDER SECRET PROMPT</conversation>",
        ),
        { status: 429 },
      );
    }
    return textResponse(model, "Fallback current summary");
  });

  const result = await summarizeCompaction(
    inputFor(
      makePrepared(),
      { model: currentModel, level: "high" },
      fake,
      {
        dedicated: { model: dedicatedModel, level: "low" },
        summaryWindowNeeded: 385000,
      },
    ),
  );

  assert.ok(result);
  assert.equal(result.summary.startsWith("Fallback current summary"), true);
  assert.equal(fake.calls.length, 2);
  assert.equal(fake.calls[0].model, dedicatedModel);
  assert.equal(fake.calls[0].options.reasoning, "low");
  assert.equal(fake.calls[1].model, currentModel);
  assert.equal(fake.calls[1].options.reasoning, "high");
  // Every attempt carries a fresh, valid uuidv7 sessionId with caching off,
  // for all providers (some providers require the routing header it drives).
  const uuidV7 = /^[0-9a-f]{8}-[0-9a-f]{4}-7[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/i;
  for (const call of fake.calls) {
    assert.equal(call.options.cacheRetention, "none");
    assert.match(call.options.sessionId, uuidV7);
  }
  assert.notEqual(fake.calls[0].options.sessionId, fake.calls[1].options.sessionId);

  assert.equal(fake.notifications.length, 1);
  const notice = fake.notifications[0];
  assert.ok(
    notice.startsWith(
      "Compaction: test/cheap failed (provider rate limit exceeded (HTTP 429)).",
    ),
  );
  assert.ok(
    notice.includes(
      "Falling back to the current model, test/large.",
    ),
  );
  assert.equal(notice.includes("upstream exploded"), false);
  assert.equal(notice.includes("super-secret-token"), false);
  assert.equal(notice.includes("sk-live-secret"), false);
  assert.equal(notice.includes("OLDER SECRET PROMPT"), false);

  assert.equal(fake.events[0], "request:test/cheap@low");
  assert.ok(fake.events[1].startsWith("notify:Compaction: test/cheap failed"));
  assert.equal(fake.events[2], "request:test/large@high");
});

test("failed attempts log sanitized metadata before fallback", async () => {
  const dedicatedModel = makeModel("test", "cheap", 500000, true);
  const currentModel = makeModel("test", "large", 1000000, true);
  const entries: SummaryFailureLogEntry[] = [];
  const events: string[] = [];
  const fake = harness((callIndex, model) => {
    events.push(`request:${model.provider}/${model.id}`);
    if (callIndex === 0) {
      throw Object.assign(
        new Error(
          "upstream exploded Authorization: Bearer super-secret-token <conversation>OLDER SECRET PROMPT</conversation>",
        ),
        {
          status: 429,
          code: "rate_limit_exceeded",
          requestId: "req_123-ABC",
          headers: { "x-request-id": "header-secret-value" },
        },
      );
    }
    return textResponse(model, "Fallback current summary");
  });

  const result = await summarizeCompaction(
    inputFor(
      makePrepared(),
      { model: currentModel, level: "high" },
      fake,
      {
        dedicated: { model: dedicatedModel, level: "low" },
        summaryWindowNeeded: 385000,
        logSummaryFailure: (entry) => {
          entries.push(entry);
          events.push(`log:${entry.model}`);
        },
      },
    ),
  );

  assert.ok(result);
  assert.equal(fake.calls.length, 2);
  assert.equal(entries.length, 1);
  const [entry] = entries;
  assert.ok(entry);
  assert.equal(Number.isNaN(Date.parse(entry.timestamp)), false);
  assert.equal(entry.model, "test/cheap");
  assert.equal(entry.thinkingLevel, "low");
  assert.equal(entry.cause, "provider rate limit exceeded (HTTP 429)");
  assert.equal(entry.status, 429);
  assert.equal(entry.providerCode, "rate_limit_exceeded");
  assert.equal(entry.requestId, "req_123-ABC");
  assert.deepEqual(Object.keys(entry), [
    "timestamp",
    "model",
    "thinkingLevel",
    "cause",
    "status",
    "providerCode",
    "requestId",
  ]);
  const serialized = JSON.stringify(entry);
  assert.equal(serialized.includes("super-secret-token"), false);
  assert.equal(serialized.includes("OLDER SECRET PROMPT"), false);
  assert.equal(serialized.includes("header-secret-value"), false);
  assert.equal(serialized.includes("upstream exploded"), false);
  assert.deepEqual(events, [
    "request:test/cheap",
    "log:test/cheap",
    "request:test/large",
  ]);
});

test("returned summary failures log Pi diagnostic metadata", async () => {
  const currentModel = makeModel("test", "large", 1000000, true);
  const entries: SummaryFailureLogEntry[] = [];
  const fake = harness((_index, model) =>
    assistantResponse(model, [], {
      stopReason: "error",
      errorMessage: "provider exploded with OLDER SECRET PROMPT",
      diagnostics: [
        {
          type: "bedrock_response_failure",
          timestamp: 123,
          details: {
            status: 429,
            errorCode: "ThrottlingException",
            requestId: "bedrock-req-123",
            body: "SECRET RESPONSE BODY",
          },
        },
      ],
    }),
  );

  await assert.rejects(() =>
    summarizeCompaction(
      inputFor(makePrepared(), { model: currentModel, level: "high" }, fake, {
        logSummaryFailure: (entry) => {
          entries.push(entry);
        },
      }),
    ),
  );

  assert.equal(entries.length, 1);
  const [entry] = entries;
  assert.ok(entry);
  assert.equal(entry.model, "test/large");
  assert.equal(entry.thinkingLevel, "high");
  assert.equal(entry.cause, "provider request failed");
  assert.equal(entry.status, 429);
  assert.equal(entry.providerCode, "ThrottlingException");
  assert.equal(entry.requestId, "bedrock-req-123");
  const serialized = JSON.stringify(entry);
  assert.equal(serialized.includes("SECRET RESPONSE BODY"), false);
  assert.equal(serialized.includes("OLDER SECRET PROMPT"), false);
});

test("returned summary failures log known fields from Pi's formatted JSON envelope", async () => {
  const currentModel = makeModel("test", "large", 1000000, true);
  const entries: SummaryFailureLogEntry[] = [];
  const rawError = `test API error (400): ${JSON.stringify({
    error: {
      code: "context_length_exceeded",
      request_id: "req_returned_1",
      message: "sk-secret-value OLDER SECRET PROMPT",
    },
  })}`;
  const fake = harness((_index, model) =>
    assistantResponse(model, [], {
      stopReason: "error",
      errorMessage: rawError,
    }),
  );

  await assert.rejects(() =>
    summarizeCompaction(
      inputFor(makePrepared(), { model: currentModel, level: "high" }, fake, {
        logSummaryFailure: (entry) => {
          entries.push(entry);
        },
      }),
    ),
  );

  assert.equal(entries.length, 1);
  const [entry] = entries;
  assert.ok(entry);
  assert.equal(entry.model, "test/large");
  assert.equal(entry.thinkingLevel, "high");
  assert.equal(entry.cause, "request exceeds the provider context window");
  assert.equal(entry.status, 400);
  assert.equal(entry.providerCode, "context_length_exceeded");
  assert.equal(entry.requestId, "req_returned_1");
  const serialized = JSON.stringify(entry);
  assert.equal(serialized.includes("sk-secret-value"), false);
  assert.equal(serialized.includes("OLDER SECRET PROMPT"), false);
});

test("unstructured prompt-like request IDs and codes are not logged", async () => {
  const currentModel = makeModel("test", "large", 1000000, true);
  const entries: SummaryFailureLogEntry[] = [];
  const fake = harness(() => {
    throw new Error(
      "provider failed request_id=req_prompt_leak code=code_prompt_leak OLDER SECRET PROMPT",
    );
  });

  await assert.rejects(() =>
    summarizeCompaction(
      inputFor(makePrepared(), { model: currentModel, level: "high" }, fake, {
        logSummaryFailure: (entry) => {
          entries.push(entry);
        },
      }),
    ),
  );

  assert.equal(entries.length, 1);
  const [entry] = entries;
  assert.ok(entry);
  assert.deepEqual(Object.keys(entry), [
    "timestamp",
    "model",
    "thinkingLevel",
    "cause",
  ]);
  const serialized = JSON.stringify(entry);
  assert.equal(serialized.includes("req_prompt_leak"), false);
  assert.equal(serialized.includes("code_prompt_leak"), false);
  assert.equal(serialized.includes("OLDER SECRET PROMPT"), false);
});

test("failure logging errors do not prevent dedicated fallback", async () => {
  const dedicatedModel = makeModel("test", "cheap", 500000, true);
  const currentModel = makeModel("test", "large", 1000000, true);
  const fake = harness((callIndex, model) => {
    if (callIndex === 0) {
      throw Object.assign(new Error("dedicated unavailable"), {
        status: 503,
        code: "provider_unavailable",
      });
    }
    return textResponse(model, "Fallback after logging failure");
  });

  const syncFailure = await summarizeCompaction(
    inputFor(
      makePrepared(),
      { model: currentModel, level: "high" },
      fake,
      {
        dedicated: { model: dedicatedModel, level: "low" },
        summaryWindowNeeded: 385000,
        logSummaryFailure: () => {
          throw new Error("log exploded");
        },
      },
    ),
  );
  assert.ok(syncFailure);
  assert.equal(syncFailure.summary.startsWith("Fallback after logging failure"), true);

  const secondFake = harness((callIndex, model) => {
    if (callIndex === 0) throw new Error("dedicated unavailable again");
    return textResponse(model, "Fallback after rejected log promise");
  });
  const rejectedFailure = await summarizeCompaction(
    inputFor(
      makePrepared(),
      { model: currentModel, level: "high" },
      secondFake,
      {
        dedicated: { model: dedicatedModel, level: "low" },
        summaryWindowNeeded: 385000,
        logSummaryFailure: async () => {
          throw new Error("async log exploded");
        },
      },
    ),
  );
  assert.ok(rejectedFailure);
  assert.equal(rejectedFailure.summary.startsWith("Fallback after rejected log promise"), true);
  assert.equal(fake.calls.length, 2);
  assert.equal(secondFake.calls.length, 2);
  assert.equal(fake.notifications.length, 1);
  assert.equal(secondFake.notifications.length, 1);
});

test("capacity skip and cancellation do not create summary failure log entries", async () => {
  const dedicatedModel = makeModel("test", "cheap", 200000, true);
  const currentModel = makeModel("test", "large", 400000, true);
  const entries: SummaryFailureLogEntry[] = [];
  const logSummaryFailure = (entry: SummaryFailureLogEntry): void => {
    entries.push(entry);
  };
  const capacityFake = harness((_index, model) =>
    textResponse(model, "Current model summary"),
  );
  const capacityResult = await summarizeCompaction(
    inputFor(makePrepared(), { model: currentModel, level: "high" }, capacityFake, {
      dedicated: { model: dedicatedModel, level: "low" },
      summaryWindowNeeded: 385000,
      logSummaryFailure,
    }),
  );
  assert.ok(capacityResult);
  assert.deepEqual(entries, []);

  const controller = new AbortController();
  controller.abort();
  const cancelledFake = harness(() => {
    throw new Error("request must not be logged as a provider failure");
  });
  const cancelled = await summarizeCompaction(
    inputFor(makePrepared(), { model: currentModel, level: "high" }, cancelledFake, {
      signal: controller.signal,
      logSummaryFailure,
    }),
  );
  assert.equal(cancelled, null);
  assert.deepEqual(entries, []);
});

test("failure causes are classified into fixed actionable phrases", () => {
  assert.equal(
    sanitizeFailureCause(
      Object.assign(new Error("provider failed with X-Custom-Secret: raw"), {
        status: 429,
        headers: { "x-custom-secret": "header-value-must-not-leak" },
      }),
    ),
    "provider rate limit exceeded (HTTP 429)",
  );
  assert.equal(
    sanitizeFailureCause("HTTP 401 Unauthorized: invalid credentials"),
    "provider authentication failed (HTTP 401)",
  );
  assert.equal(
    sanitizeFailureCause(new Error("request timed out after 30s")),
    "provider request timed out",
  );
  assert.equal(
    sanitizeFailureCause(new Error("socket hang up")),
    "provider connection failed",
  );
  assert.equal(
    sanitizeFailureCause(new Error("context_length_exceeded")),
    "request exceeds the provider context window",
  );
  assert.equal(
    sanitizeFailureCause(new Error("Internal Server Error")),
    "provider server error",
  );
  assert.equal(
    sanitizeFailureCause(new Error("unrecognized upstream failure")),
    "provider request failed",
  );
});

test("failure causes never echo arbitrary headers or truncated conversation fragments", () => {
  const arbitraryHeader = "ARBITRARY_HEADER_VALUE_73f8";
  const truncatedFragment = "TRUNCATED_ESCAPED_CONVERSATION_19b2";
  const raw = `Error: provider request failed X-Custom-Secret: ${arbitraryHeader} {"conversation":"<conversation>\\n${truncatedFragment}\\u003c/conversation\\u003e...`;
  const reason = sanitizeFailureCause(raw);

  assert.equal(reason, "provider request failed");
  assert.equal(reason.includes(arbitraryHeader), false);
  assert.equal(reason.includes(truncatedFragment), false);
  assert.equal(reason.includes("X-Custom-Secret"), false);
  assert.equal(reason.includes("<conversation>"), false);
  assert.ok(reason.length <= 60);

  const knownStatusReason = sanitizeFailureCause(
    Object.assign(new Error(raw), { status: 500 }),
  );
  assert.equal(knownStatusReason, "provider server error (HTTP 500)");
  assert.equal(knownStatusReason.includes(arbitraryHeader), false);
  assert.equal(knownStatusReason.includes(truncatedFragment), false);
});

test("abort before work and abort during dedicated attempt return null without fallback", async () => {
  const dedicatedModel = makeModel("test", "cheap", 500000, true);
  const currentModel = makeModel("test", "large", 1000000, true);
  const controller = new AbortController();
  controller.abort();
  const preAborted = harness(() => {
    throw new Error("request must not run after pre-abort");
  });

  const cancelledBefore = await summarizeCompaction(
    inputFor(
      makePrepared(),
      { model: currentModel, level: "high" },
      preAborted,
      {
        dedicated: { model: dedicatedModel, level: "low" },
        signal: controller.signal,
      },
    ),
  );

  assert.equal(cancelledBefore, null);
  assert.equal(preAborted.calls.length, 0);
  assert.deepEqual(preAborted.notifications, []);

  const duringController = new AbortController();
  const duringFake = harness((callIndex) => {
    assert.equal(callIndex, 0);
    duringController.abort();
    const error = new Error("cancelled");
    error.name = "AbortError";
    throw error;
  });

  const cancelledDuring = await summarizeCompaction(
    inputFor(
      makePrepared(),
      { model: currentModel, level: "high" },
      duringFake,
      {
        dedicated: { model: dedicatedModel, level: "low" },
        signal: duringController.signal,
      },
    ),
  );

  assert.equal(cancelledDuring, null);
  assert.equal(duringFake.calls.length, 1);
  assert.equal(duringFake.calls[0].model, dedicatedModel);
  assert.deepEqual(duringFake.notifications, []);
  assert.deepEqual(duringFake.events, ["request:test/cheap@low"]);

  const responseAbortFake = harness((_index, model) =>
    assistantResponse(model, [], { stopReason: "aborted" }),
  );
  const cancelledResponse = await summarizeCompaction(
    inputFor(
      makePrepared(),
      { model: currentModel, level: "high" },
      responseAbortFake,
      {
        dedicated: { model: dedicatedModel, level: "low" },
      },
    ),
  );
  assert.equal(cancelledResponse, null);
  assert.equal(responseAbortFake.calls.length, 1);
  assert.deepEqual(responseAbortFake.notifications, []);
});

test("second failure returns no result and does not retry again", async () => {
  const dedicatedModel = makeModel("test", "cheap", 500000, true);
  const currentModel = makeModel("test", "large", 1000000, true);
  const fake = harness((callIndex) => {
    if (callIndex === 0) throw new Error("dedicated broke");
    throw new Error("current broke with sk-current-secret");
  });

  await assert.rejects(
    () =>
      summarizeCompaction(
        inputFor(
          makePrepared(),
          { model: currentModel, level: "high" },
          fake,
          {
            dedicated: { model: dedicatedModel, level: "low" },
          },
        ),
      ),
    (error: unknown) => {
      assert.ok(error instanceof Error);
      assert.ok(error.message.includes("provider request failed"));
      assert.ok(error.message.includes("test/large"));
      assert.equal(error.message.includes("current broke"), false);
      assert.equal(error.message.includes("sk-current-secret"), false);
      return true;
    },
  );

  assert.equal(fake.calls.length, 2);
  assert.deepEqual(
    fake.calls.map((call) => `${call.model.provider}/${call.model.id}`),
    ["test/cheap", "test/large"],
  );
  assert.equal(fake.notifications.length, 1);
  assert.equal(fake.events[0], "request:test/cheap@low");
  assert.ok(fake.events[1].startsWith("notify:"));
  assert.equal(fake.events[2], "request:test/large@high");
});

test("identical dedicated and current selection does not make a second request", async () => {
  const model = makeModel("test", "same", 1000000, true);
  const fake = harness(() => {
    throw new Error("same selection failed");
  });

  await assert.rejects(
    () =>
      summarizeCompaction(
        inputFor(
          makePrepared(),
          { model, level: "high" },
          fake,
          { dedicated: { model, level: "high" } },
        ),
      ),
    (error: unknown) => {
      assert.ok(error instanceof Error);
      assert.ok(error.message.includes("provider request failed"));
      assert.ok(error.message.includes("test/same"));
      assert.equal(error.message.includes("same selection failed"), false);
      return true;
    },
  );

  assert.equal(fake.calls.length, 1);
  assert.deepEqual(fake.notifications, []);
});

test("split-turn fallback keeps completed history work and only retries prefix on current", async () => {
  const dedicatedModel = makeModel("test", "cheap", 500000, true);
  const currentModel = makeModel("test", "large", 1000000, true);
  const prepared = makePrepared({
    previousSummary: "PREVIOUS_SUMMARY_MARKER",
    history: [userMessage("HISTORY_MARKER")],
    turnPrefix: [userMessage("PREFIX_MARKER")],
  });
  const firstUsage = makeUsage({
    input: 100,
    output: 20,
    reasoning: 7,
    cacheWrite1h: 2,
    totalTokens: 127,
    cost: {
      input: 0.1,
      output: 0.2,
      cacheRead: 0.03,
      cacheWrite: 0.04,
      total: 0.37,
      totalFromProvider: true,
    },
  });
  const secondUsage = makeUsage({
    input: 50,
    output: 10,
    reasoning: undefined,
    totalTokens: 63,
    cost: {
      input: 0.05,
      output: 0.1,
      cacheRead: 0.03,
      cacheWrite: 0.04,
      total: 0.22,
      totalFromProvider: true,
    },
  });

  const fake = harness((callIndex, model) => {
    if (callIndex === 0) {
      return textResponse(model, "DEDICATED HISTORY SUMMARY", firstUsage);
    }
    if (callIndex === 1) {
      throw Object.assign(new Error("prefix dedicated exploded with secret"), {
        status: 503,
      });
    }
    return textResponse(model, "CURRENT PREFIX SUMMARY", secondUsage);
  });

  const result = await summarizeCompaction(
    inputFor(
      prepared,
      { model: currentModel, level: "high" },
      fake,
      {
        dedicated: { model: dedicatedModel, level: "low" },
        summaryWindowNeeded: 385000,
        customInstructions: "focus on corrections",
      },
    ),
  );

  assert.ok(result);
  assert.equal(
    result.summary,
    `DEDICATED HISTORY SUMMARY\n\n---\n\n**Turn Context (split turn):**\n\nCURRENT PREFIX SUMMARY${formatFileTags(
      ["src/a.ts", "src/z.ts"],
      ["src/b.ts"],
    )}`,
  );
  assert.equal(fake.calls.length, 3);
  assert.deepEqual(
    fake.calls.map((call) => `${call.model.provider}/${call.model.id}`),
    ["test/cheap", "test/cheap", "test/large"],
  );
  assert.deepEqual(
    fake.calls.map((call) => call.options.reasoning),
    ["low", "low", "high"],
  );
  assert.equal(fake.calls[0].prompt.includes("HISTORY_MARKER"), true);
  assert.equal(fake.calls[0].prompt.includes("PREFIX_MARKER"), false);
  assert.equal(fake.calls[0].prompt.includes("<previous-summary>"), true);
  assert.ok(
    fake.calls[0].prompt.includes(
      "The messages above are NEW conversation messages",
    ),
  );
  assert.equal(fake.calls[0].prompt.includes("PREFIX_MARKER"), false);
  assert.ok(fake.calls[0].prompt.endsWith("\n\nAdditional focus: focus on corrections"));

  assert.equal(fake.calls[1].prompt.includes("PREFIX_MARKER"), true);
  assert.equal(fake.calls[1].prompt.includes("HISTORY_MARKER"), false);
  assert.ok(fake.calls[1].prompt.startsWith("# Conversation\n"));
  assert.ok(fake.calls[1].prompt.endsWith("\n\nAdditional focus: focus on corrections"));
  assert.equal(fake.calls[2].prompt, fake.calls[1].prompt);

  assert.equal(fake.notifications.length, 1);
  assert.ok(
    fake.notifications[0].includes(
      "Compaction: test/cheap failed (provider temporarily unavailable (HTTP 503)). Falling back to the current model, test/large.",
    ),
  );
  assert.equal(
    fake.notifications[0].includes("prefix dedicated exploded"),
    false,
  );
  assert.deepEqual(fake.events, [
    "request:test/cheap@low",
    "request:test/cheap@low",
    `notify:${fake.notifications[0]}`,
    "request:test/large@high",
  ]);

  const combinedUsage = result.usage;
  assert.ok(combinedUsage);
  assert.equal(combinedUsage.input, 150);
  assert.equal(combinedUsage.output, 30);
  assert.equal(combinedUsage.cacheRead, 4);
  assert.equal(combinedUsage.cacheWrite, 6);
  assert.equal(combinedUsage.cacheWrite1h, 2);
  assert.equal(combinedUsage.reasoning, 7);
  assert.equal(Object.hasOwn(combinedUsage, "imageOutput"), false);
  assert.equal(combinedUsage.totalTokens, 190);
  assert.equal(Math.abs(combinedUsage.cost.input - 0.15) < 1e-9, true);
  assert.equal(Math.abs(combinedUsage.cost.output - 0.3) < 1e-9, true);
  assert.equal(Math.abs(combinedUsage.cost.total - 0.59) < 1e-9, true);
  assert.equal(combinedUsage.cost.totalFromProvider, true);
});

test("prefix-only split uses previous summary as history and makes one prefix call", async () => {
  const model = makeModel("test", "large", 1000000, true);
  const prepared = makePrepared({
    previousSummary: "PRIOR_SUMMARY_MARKER",
    history: [],
    turnPrefix: [userMessage("PREFIX_ONLY_MARKER")],
    details: {
      kind: "pi-customized-compaction",
      version: 1,
      readFiles: [],
      modifiedFiles: [],
    },
  });
  const fake = harness((_index, selected) =>
    textResponse(selected, "PREFIX RESULT"),
  );

  const result = await summarizeCompaction(
    inputFor(prepared, { model, level: "high" }, fake, {
      customInstructions: "prefix focus",
    }),
  );

  assert.ok(result);
  assert.equal(
    result.summary,
    "PRIOR_SUMMARY_MARKER\n\n---\n\n**Turn Context (split turn):**\n\nPREFIX RESULT",
  );
  assert.equal(fake.calls.length, 1);
  assert.equal(fake.calls[0].prompt.includes("PREFIX_ONLY_MARKER"), true);
  assert.equal(fake.calls[0].prompt.includes("PRIOR_SUMMARY_MARKER"), false);
  assert.ok(fake.calls[0].prompt.endsWith("\n\nAdditional focus: prefix focus"));
  assert.deepEqual(fake.notifications, []);

  const noPreviousFake = harness((_index, selected) =>
    textResponse(selected, "ONLY PREFIX RESULT"),
  );
  const noPrevious = await summarizeCompaction(
    inputFor(
      { ...prepared, previousSummary: undefined },
      { model, level: "high" },
      noPreviousFake,
    ),
  );
  assert.ok(noPrevious);
  assert.equal(
    noPrevious.summary,
    "No prior history.\n\n---\n\n**Turn Context (split turn):**\n\nONLY PREFIX RESULT",
  );
  assert.equal(noPreviousFake.calls.length, 1);
});

test("unusable current responses fail without inventing usage", async () => {
  const model = makeModel("test", "large", 1000000, true);
  const cases: Array<{
    name: string;
    response: AssistantMessage;
    reason: string;
    excluded?: string[];
  }> = [
    {
      name: "error stop",
      response: assistantResponse(
        model,
        [],
        {
          stopReason: "error",
          errorMessage: "provider error boom sk-secret-value",
        },
      ),
      reason: "provider request failed",
      excluded: ["provider error boom", "sk-secret-value"],
    },
    {
      name: "length stop",
      response: assistantResponse(
        model,
        [{ type: "text", text: "partial draft" }],
        { stopReason: "length" },
      ),
      reason: "generation hit the output token limit",
    },
    {
      name: "tool call",
      response: assistantResponse(
        model,
        [{ type: "toolCall", id: "t1", name: "read", arguments: {} }],
        { stopReason: "toolUse" },
      ),
      reason: "response attempted to call a tool",
    },
    {
      name: "toolUse stop without tool call blocks",
      response: assistantResponse(
        model,
        [{ type: "text", text: "looks like summary text" }],
        { stopReason: "toolUse" },
      ),
      reason: "response attempted to call a tool",
    },
    {
      name: "blank text",
      response: assistantResponse(model, [
        { type: "thinking", thinking: "hidden" },
        { type: "text", text: " \n " },
      ]),
      reason: "response contained no summary text",
    },
  ];

  for (const testCase of cases) {
    const fake = harness(() => testCase.response);
    await assert.rejects(
      () =>
        summarizeCompaction(
          inputFor(makePrepared(), { model, level: "high" }, fake),
        ),
      (error: unknown) => {
        assert.ok(error instanceof Error);
        assert.ok(error.message.includes(testCase.reason));
        assert.ok(error.message.includes("test/large"));
        for (const excluded of testCase.excluded ?? []) {
          assert.equal(error.message.includes(excluded), false);
        }
        return true;
      },
    );
    assert.equal(fake.calls.length, 1);
    assert.deepEqual(fake.notifications, []);
  }
});

test("missing usage is omitted rather than invented", async () => {
  const model = makeModel("test", "large", 1000000, true);
  const response = textResponse(model, "No usage here");
  delete (response as { usage?: Usage }).usage;
  const fake = harness(() => response);

  const result = await summarizeCompaction(
    inputFor(makePrepared(), { model, level: "high" }, fake),
  );

  assert.ok(result);
  assert.equal(result.summary.startsWith("No usage here"), true);
  assert.equal(Object.hasOwn(result, "usage"), false);
});

test("reasoning option is omitted for off and non-reasoning models", async () => {
  const reasoningModel = makeModel("test", "reasoner", 1000000, true);
  const nonReasoningModel = makeModel("test", "plain", 1000000, false);

  const offFake = harness((_index, model) => textResponse(model, "Off summary"));
  const offResult = await summarizeCompaction(
    inputFor(makePrepared(), { model: reasoningModel, level: "off" }, offFake),
  );
  assert.ok(offResult);
  assert.equal(offFake.calls.length, 1);
  assert.equal(Object.hasOwn(offFake.calls[0].options, "reasoning"), false);
  assert.equal(offFake.calls[0].options.cacheRetention, "none");

  const plainFake = harness((_index, model) => textResponse(model, "Plain summary"));
  const plainResult = await summarizeCompaction(
    inputFor(
      makePrepared(),
      { model: nonReasoningModel, level: "high" },
      plainFake,
    ),
  );
  assert.ok(plainResult);
  assert.equal(plainFake.calls.length, 1);
  assert.equal(Object.hasOwn(plainFake.calls[0].options, "reasoning"), false);
});

test("empty prepared slices fail safely without a request", async () => {
  const model = makeModel("test", "large", 1000000, true);
  const fake = harness(() => {
    throw new Error("must not request empty prepared input");
  });

  await assert.rejects(
    () =>
      summarizeCompaction(
        inputFor(
          makePrepared({ history: [], turnPrefix: [] }),
          { model, level: "high" },
          fake,
        ),
      ),
    /no conversation to summarize/i,
  );
  assert.equal(fake.calls.length, 0);
  assert.deepEqual(fake.notifications, []);
});
