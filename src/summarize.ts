/**
 * Execute, fall back from a dedicated summarizer, and assemble a compaction
 * result. Provider execution and diagnostics are injected so the core can be
 * tested offline with scripted requests.
 */
import { uuidv7 } from "@earendil-works/pi-ai";
import type {
  Api,
  AssistantMessage,
  Context,
  Model,
  ModelThinkingLevel,
  Usage,
} from "@earendil-works/pi-ai";
import type { CompactionResult } from "@earendil-works/pi-coding-agent";
import type { PreparedCompaction } from "./prepare.ts";
import {
  buildSummaryPrompt,
  buildTurnPrefixPrompt,
  createSummaryContext,
} from "./prompts.ts";

export interface SummarizationSelection {
  model: Model<Api>;
  level: ModelThinkingLevel;
}

export interface SummarizationRequestOptions {
  signal?: AbortSignal;
  reasoning?: Exclude<ModelThinkingLevel, "off">;
  cacheRetention: "none";
  sessionId: string;
}

export type SummarizationRequest = (
  model: Model<Api>,
  context: Context,
  options: SummarizationRequestOptions,
) => Promise<AssistantMessage>;

export interface SummaryFailureLogEntry {
  timestamp: string;
  model: string;
  thinkingLevel: ModelThinkingLevel;
  cause: string;
  status?: number;
  providerCode?: string;
  requestId?: string;
}

export type SummaryFailureLogger = (
  entry: SummaryFailureLogEntry,
) => void | Promise<void>;

export interface SummarizeCompactionInput {
  prepared: PreparedCompaction;
  current: SummarizationSelection;
  dedicated?: SummarizationSelection;
  summaryWindowNeeded: number;
  customInstructions?: string;
  signal?: AbortSignal;
  request: SummarizationRequest;
  notify: (message: string) => void;
  logSummaryFailure?: SummaryFailureLogger;
}

type AttemptResult =
  | { kind: "success"; text: string; usage?: Usage }
  | { kind: "cancelled" }
  | { kind: "failed"; cause: string };

function modelLabel(model: Model<Api>): string {
  return `${model.provider}/${model.id}`;
}

function formatTokenCount(tokens: number): string {
  if (tokens >= 1000) {
    const thousands = Math.round((tokens / 1000) * 10) / 10;
    return `${thousands}k`;
  }
  return String(tokens);
}

function isSameSelection(
  first: SummarizationSelection,
  second: SummarizationSelection,
): boolean {
  return (
    first.model.provider === second.model.provider &&
    first.model.id === second.model.id &&
    first.level === second.level
  );
}

function isAbortError(error: unknown): boolean {
  if (typeof error !== "object" || error === null) return false;
  const candidate = error as { name?: unknown; code?: unknown };
  return candidate.name === "AbortError" || candidate.code === "ABORT_ERR";
}

function rawCause(error: unknown): string {
  if (typeof error === "string") return error;
  if (typeof error === "object" && error !== null) {
    const candidate = error as { message?: unknown; errorMessage?: unknown };
    if (typeof candidate.message === "string") return candidate.message;
    if (typeof candidate.errorMessage === "string") return candidate.errorMessage;
  }
  return "";
}

function structuredStatus(error: unknown, depth = 0): number | undefined {
  if (depth > 2 || typeof error !== "object" || error === null) return undefined;
  const record = error as Record<string, unknown>;
  for (const key of ["status", "statusCode"]) {
    const value = record[key];
    if (
      typeof value === "number" &&
      Number.isInteger(value) &&
      value >= 400 &&
      value <= 599
    ) {
      return value;
    }
  }
  for (const key of ["response", "cause", "error"]) {
    const status = structuredStatus(record[key], depth + 1);
    if (status !== undefined) return status;
  }
  return undefined;
}

function statusFromMessage(message: string): number | undefined {
  const match =
    /\b(?:http(?:\/\d(?:\.\d)?)?|status(?:\s+code)?|error(?:\s+code)?|code)\b\s*[:=]?\s*([45]\d{2})\b/i.exec(
      message,
    ) ??
    /^\s*(?:error\s*[:=-]\s*)?([45]\d{2})\b/i.exec(message);
  return match ? Number(match[1]) : undefined;
}

function causeForStatus(status: number): string {
  switch (status) {
    case 400:
      return "provider rejected the request (HTTP 400)";
    case 401:
      return "provider authentication failed (HTTP 401)";
    case 403:
      return "provider authorization failed (HTTP 403)";
    case 404:
      return "provider model or endpoint not found (HTTP 404)";
    case 408:
      return "provider request timed out (HTTP 408)";
    case 413:
      return "summary request too large for provider (HTTP 413)";
    case 429:
      return "provider rate limit exceeded (HTTP 429)";
    case 502:
      return "provider gateway error (HTTP 502)";
    case 503:
      return "provider temporarily unavailable (HTTP 503)";
    case 504:
      return "provider gateway timed out (HTTP 504)";
  }
  if (status >= 500) return `provider server error (HTTP ${status})`;
  return `provider rejected the request (HTTP ${status})`;
}

function causeFromMessage(message: string): string | undefined {
  const lower = message.toLowerCase();

  if (
    /\b(?:econnreset|econnrefused|enotfound|eai_again|network error|fetch failed|connection (?:failed|refused|reset|closed)|socket hang up)\b/.test(
      lower,
    )
  ) {
    return "provider connection failed";
  }
  if (
    /\b(?:rate[_ -]?limit(?:ed)?|too many requests|quota exceeded)\b/.test(
      lower,
    )
  ) {
    return "provider rate limit exceeded";
  }
  if (
    /\b(?:invalid[_ ]api[_ ]key|invalid authentication|authentication failed|incorrect api key|unauthorized)\b/.test(
      lower,
    )
  ) {
    return "provider authentication failed";
  }
  if (
    /\b(?:context[_ ]length[_ ]exceeded|maximum context length|context window|too many tokens|prompt is too long)\b/.test(
      lower,
    )
  ) {
    return "request exceeds the provider context window";
  }
  if (/\b(?:model[_ ]not[_ ]found|model not found|endpoint not found)\b/.test(lower)) {
    return "provider model or endpoint not found";
  }
  if (/\b(?:service unavailable|temporarily unavailable|overloaded|server is busy)\b/.test(lower)) {
    return "provider temporarily unavailable";
  }
  if (/\b(?:internal server error|server error|bad gateway|gateway timeout)\b/.test(lower)) {
    return "provider server error";
  }
  if (/\b(?:etimedout|timed?\s*out|timeout|deadline exceeded)\b/.test(lower)) {
    return "provider request timed out";
  }
  if (/\b(?:invalid request|bad request|unprocessable entity)\b/.test(lower)) {
    return "provider rejected the request";
  }
  return undefined;
}

/**
 * Reduce a provider/request failure to a short, fixed diagnostic cause.
 * Provider-controlled text is only classified, never echoed: it can contain
 * prompts, response bodies, request headers, or credentials.
 */
export function sanitizeFailureCause(error: unknown): string {
  const message = rawCause(error);
  const status = structuredStatus(error) ?? statusFromMessage(message);
  if (status !== undefined) return causeForStatus(status);
  return causeFromMessage(message) ?? "provider request failed";
}

const PROVIDER_CODE_KEYS = ["providerCode", "errorCode", "error_code", "code"] as const;
const REQUEST_ID_KEYS = ["requestId", "request_id", "requestID", "xRequestId"] as const;
const REQUEST_ID_HEADER_KEYS = [
  "x-request-id",
  "request-id",
  "x-requestid",
  "requestid",
] as const;
const SAFE_TOKEN_PATTERN = /^[A-Za-z0-9][A-Za-z0-9._-]*$/;
const SUSPICIOUS_TOKEN_PATTERN =
  /^sk-|secret|bearer|authorization|password|credential/i;

type MetadataRecord = Record<string, unknown>;

interface FailureMetadata {
  cause: string;
  status?: number;
  providerCode?: string;
  requestId?: string;
}

type FailureFields = Omit<FailureMetadata, "cause">;

function asRecord(value: unknown): MetadataRecord | undefined {
  return typeof value === "object" && value !== null && !Array.isArray(value)
    ? (value as MetadataRecord)
    : undefined;
}

function safeIdentifier(value: unknown, maxLength: number): string | undefined {
  if (typeof value !== "string") return undefined;
  const trimmed = value.trim();
  if (!trimmed || trimmed.length > maxLength) return undefined;
  if (!SAFE_TOKEN_PATTERN.test(trimmed)) return undefined;
  if (SUSPICIOUS_TOKEN_PATTERN.test(trimmed)) return undefined;
  return trimmed;
}

function httpStatus(record: MetadataRecord | undefined): number | undefined {
  if (!record) return undefined;
  for (const key of ["status", "statusCode"] as const) {
    const value = record[key];
    if (
      typeof value === "number" &&
      Number.isInteger(value) &&
      value >= 400 &&
      value <= 599
    ) {
      return value;
    }
  }
  return undefined;
}

function identifier(
  record: MetadataRecord | undefined,
  keys: readonly string[],
  maxLength: number,
): string | undefined {
  if (!record) return undefined;
  for (const key of keys) {
    const found = safeIdentifier(record[key], maxLength);
    if (found) return found;
  }
  return undefined;
}

function requestIdFromHeaders(record: MetadataRecord | undefined): string | undefined {
  const headers = asRecord(record?.headers);
  if (!headers) return undefined;
  for (const [key, value] of Object.entries(headers)) {
    if (!(REQUEST_ID_HEADER_KEYS as readonly string[]).includes(key.toLowerCase())) continue;
    const found = safeIdentifier(value, 128);
    if (found) return found;
  }
  return undefined;
}

function metadataFromRecord(record: MetadataRecord | undefined): FailureFields {
  if (!record) return {};
  const nestedError = asRecord(record.error);
  const status = httpStatus(record) ?? httpStatus(nestedError);
  const providerCode =
    identifier(record, PROVIDER_CODE_KEYS, 64) ??
    identifier(nestedError, PROVIDER_CODE_KEYS, 64);
  const requestId =
    identifier(record, REQUEST_ID_KEYS, 128) ??
    identifier(nestedError, REQUEST_ID_KEYS, 128) ??
    requestIdFromHeaders(record) ??
    requestIdFromHeaders(nestedError);
  return {
    ...(status !== undefined ? { status } : {}),
    ...(providerCode ? { providerCode } : {}),
    ...(requestId ? { requestId } : {}),
  };
}

function mergeFailureFields(...sources: FailureFields[]): FailureFields {
  const merged: FailureFields = {};
  for (const source of sources) {
    merged.status ??= source.status;
    merged.providerCode ??= source.providerCode;
    merged.requestId ??= source.requestId;
  }
  return merged;
}

function metadataFromThrownError(error: unknown): FailureFields {
  const record = asRecord(error);
  if (!record) return {};
  return mergeFailureFields(
    metadataFromRecord(record),
    metadataFromRecord(asRecord(record.response)),
    metadataFromRecord(asRecord(record.error)),
    metadataFromRecord(asRecord(record.cause)),
  );
}

function metadataFromDiagnostics(
  diagnostics: AssistantMessage["diagnostics"],
): FailureFields {
  let merged: FailureFields = {};
  for (const diagnostic of diagnostics ?? []) {
    merged = mergeFailureFields(
      merged,
      metadataFromRecord(asRecord(diagnostic.details)),
    );
  }
  return merged;
}

function parseJsonRecord(text: string): MetadataRecord | undefined {
  try {
    return asRecord(JSON.parse(text) as unknown);
  } catch {
    return undefined;
  }
}

/**
 * Read metadata only from a complete JSON object, or from Pi's formatted
 * `<provider> API error (<status>): <body>` envelope. Arbitrary error text
 * is never scanned for codes or request IDs.
 */
function metadataFromMessage(message: string): FailureFields {
  const trimmed = message.trim();
  const parsed = parseJsonRecord(trimmed);
  if (parsed) return metadataFromRecord(parsed);

  const match = /^.+ API error \(([45]\d{2})\):\s*([\s\S]*)$/.exec(trimmed);
  if (!match?.[1]) return {};
  const body = match[2] ? parseJsonRecord(match[2].trim()) : undefined;
  return {
    ...(body ? metadataFromRecord(body) : {}),
    status: Number(match[1]),
  };
}



function failureMetadata(
  source: unknown,
  cause: string,
  diagnostics?: AssistantMessage["diagnostics"],
): FailureMetadata {
  const message = typeof source === "string" ? source : rawCause(source);
  return {
    cause,
    ...mergeFailureFields(
      metadataFromDiagnostics(diagnostics),
      metadataFromThrownError(source),
      metadataFromMessage(message),
    ),
  };
}

async function recordSummaryFailure(
  logger: SummaryFailureLogger | undefined,
  selection: SummarizationSelection,
  metadata: FailureMetadata,
): Promise<void> {
  if (!logger) return;
  const entry: SummaryFailureLogEntry = {
    timestamp: new Date().toISOString(),
    model: modelLabel(selection.model),
    thinkingLevel: selection.level,
    cause: metadata.cause,
    ...(metadata.status !== undefined ? { status: metadata.status } : {}),
    ...(metadata.providerCode ? { providerCode: metadata.providerCode } : {}),
    ...(metadata.requestId ? { requestId: metadata.requestId } : {}),
  };
  try {
    await logger(entry);
  } catch {
    // Logging is best-effort: never let it change fallback or the result.
  }
}

function textFromResponse(response: AssistantMessage): string {
  if (!Array.isArray(response.content)) return "";
  return response.content
    .filter(
      (block) =>
        block &&
        block.type === "text" &&
        typeof block.text === "string" &&
        block.text.trim().length > 0,
    )
    .map((block) => (block.type === "text" ? block.text : ""))
    .join("\n");
}

function requestOptionsFor(
  selection: SummarizationSelection,
  signal?: AbortSignal,
): SummarizationRequestOptions {
  const options: SummarizationRequestOptions = {
    cacheRetention: "none",
    sessionId: uuidv7(),
  };
  if (signal) options.signal = signal;
  if (selection.model.reasoning && selection.level !== "off") {
    options.reasoning = selection.level;
  }
  return options;
}

async function executeAttempt(
  selection: SummarizationSelection,
  promptText: string,
  request: SummarizationRequest,
  signal: AbortSignal | undefined,
  logSummaryFailure?: SummaryFailureLogger,
): Promise<AttemptResult> {
  const fail = async (metadata: FailureMetadata): Promise<AttemptResult> => {
    await recordSummaryFailure(logSummaryFailure, selection, metadata);
    return { kind: "failed", cause: metadata.cause };
  };
  if (signal?.aborted) return { kind: "cancelled" };

  let response: AssistantMessage;
  try {
    response = await request(
      selection.model,
      createSummaryContext(promptText),
      requestOptionsFor(selection, signal),
    );
  } catch (error) {
    if (signal?.aborted || isAbortError(error)) return { kind: "cancelled" };
    const cause = sanitizeFailureCause(error);
    return fail(failureMetadata(error, cause));
  }

  if (signal?.aborted || response.stopReason === "aborted") {
    return { kind: "cancelled" };
  }
  if (response.stopReason === "error") {
    const source = response.errorMessage ?? "";
    return fail(
      failureMetadata(source, sanitizeFailureCause(source), response.diagnostics),
    );
  }
  if (response.stopReason === "length") {
    return fail({ cause: "generation hit the output token limit" });
  }
  if (
    response.stopReason === "toolUse" ||
    (Array.isArray(response.content) &&
      response.content.some((block) => block && block.type === "toolCall"))
  ) {
    return fail({ cause: "response attempted to call a tool" });
  }

  const text = textFromResponse(response);
  if (!text) {
    return fail({ cause: "response contained no summary text" });
  }

  const usage = response.usage;
  return usage && typeof usage === "object"
    ? { kind: "success", text, usage }
    : { kind: "success", text };
}

function addUsage(first: Usage, second: Usage): Usage {
  const totalFromProvider =
    first.cost.totalFromProvider !== undefined ||
    second.cost.totalFromProvider !== undefined
      ? {
          totalFromProvider:
            first.cost.totalFromProvider === true &&
            second.cost.totalFromProvider === true,
        }
      : {};
  return {
    input: first.input + second.input,
    output: first.output + second.output,
    cacheRead: first.cacheRead + second.cacheRead,
    cacheWrite: first.cacheWrite + second.cacheWrite,
    ...(first.cacheWrite1h !== undefined || second.cacheWrite1h !== undefined
      ? { cacheWrite1h: (first.cacheWrite1h ?? 0) + (second.cacheWrite1h ?? 0) }
      : {}),
    ...(first.reasoning !== undefined || second.reasoning !== undefined
      ? { reasoning: (first.reasoning ?? 0) + (second.reasoning ?? 0) }
      : {}),
    ...(first.imageOutput !== undefined || second.imageOutput !== undefined
      ? { imageOutput: (first.imageOutput ?? 0) + (second.imageOutput ?? 0) }
      : {}),
    totalTokens: first.totalTokens + second.totalTokens,
    cost: {
      input: first.cost.input + second.cost.input,
      output: first.cost.output + second.cost.output,
      cacheRead: first.cost.cacheRead + second.cost.cacheRead,
      cacheWrite: first.cost.cacheWrite + second.cost.cacheWrite,
      total: first.cost.total + second.cost.total,
      ...totalFromProvider,
    },
  };
}

function combineUsages(usages: Usage[]): Usage | undefined {
  if (usages.length === 0) return undefined;
  if (usages.length === 1) return usages[0];
  return usages.reduce(addUsage);
}

/**
 * Append the extension-owned read/modified file tags. Empty lists are omitted.
 */
export function formatFileTags(
  readFiles: readonly string[],
  modifiedFiles: readonly string[],
): string {
  const sections: string[] = [];
  if (readFiles.length > 0) {
    sections.push(`<read-files>\n${readFiles.join("\n")}\n</read-files>`);
  }
  if (modifiedFiles.length > 0) {
    sections.push(
      `<modified-files>\n${modifiedFiles.join("\n")}\n</modified-files>`,
    );
  }
  return sections.length > 0 ? `\n\n${sections.join("\n\n")}` : "";
}

/**
 * Generate all needed summary parts and return a complete compaction result.
 * Returns null only when cancelled/aborted; a failed current model or failed
 * fallback throws a safe, user-reportable Error.
 */
export async function summarizeCompaction(
  input: SummarizeCompactionInput,
): Promise<CompactionResult<PreparedCompaction["details"]> | null> {
  if (input.signal?.aborted) return null;

  const current: SummarizationSelection = {
    model: input.current.model,
    level: input.current.level,
  };
  let active: SummarizationSelection = current;
  let dedicatedEligibleForFallback = false;

  if (input.dedicated) {
    const dedicated: SummarizationSelection = {
      model: input.dedicated.model,
      level: input.dedicated.level,
    };
    if (dedicated.model.contextWindow < input.summaryWindowNeeded) {
      if (isSameSelection(dedicated, current)) {
        throw new Error(
          `Compaction: ${modelLabel(dedicated.model)} has a ${formatTokenCount(dedicated.model.contextWindow)} window; the estimated requirement is ${formatTokenCount(input.summaryWindowNeeded)}.`,
        );
      }
      input.notify(
        `Compaction: ${modelLabel(dedicated.model)} has a ${formatTokenCount(dedicated.model.contextWindow)} window; the estimated requirement is ${formatTokenCount(input.summaryWindowNeeded)}. Falling back to the current model, ${modelLabel(current.model)}.`,
      );
      active = current;
    } else {
      active = dedicated;
      dedicatedEligibleForFallback = true;
    }
  }

  const usageParts: Usage[] = [];

  const runPart = async (
    promptText: string,
    label: string,
  ): Promise<string | null> => {
    let result = await executeAttempt(
      active,
      promptText,
      input.request,
      input.signal,
      input.logSummaryFailure,
    );

    if (result.kind === "cancelled") return null;
    if (result.kind === "failed") {
      if (!dedicatedEligibleForFallback) {
        throw new Error(
          `Compaction: ${label} failed on ${modelLabel(active.model)}: ${result.cause}`,
        );
      }

      // A dedicated selection identical to the current one is not retried.
      if (isSameSelection(active, current)) {
        throw new Error(
          `Compaction: ${label} failed on ${modelLabel(active.model)}: ${result.cause}`,
        );
      }

      const failed = active;
      input.notify(
        `Compaction: ${modelLabel(failed.model)} failed (${result.cause}). Falling back to the current model, ${modelLabel(current.model)}.`,
      );
      active = current;
      dedicatedEligibleForFallback = false;

      result = await executeAttempt(
        active,
        promptText,
        input.request,
        input.signal,
        input.logSummaryFailure,
      );
      if (result.kind === "cancelled") return null;
      if (result.kind === "failed") {
        throw new Error(
          `Compaction: ${label} failed on ${modelLabel(active.model)}: ${result.cause}`,
        );
      }
    }

    if (result.usage) usageParts.push(result.usage);
    return result.text;
  };

  const { prepared } = input;
  const hasHistory = prepared.history.length > 0;
  const hasTurnPrefix = prepared.turnPrefix.length > 0;
  if (!hasHistory && !hasTurnPrefix) {
    throw new Error("Compaction produced no conversation to summarize.");
  }

  let summary: string;
  if (hasTurnPrefix) {
    let historyText = prepared.previousSummary ?? "No prior history.";
    if (hasHistory) {
      const historyPrompt = buildSummaryPrompt({
        history: prepared.history,
        previousSummary: prepared.previousSummary,
        customInstructions: input.customInstructions,
      });
      const historyResult = await runPart(historyPrompt, "summary");
      if (historyResult === null) return null;
      historyText = historyResult;
    }

    const prefixPrompt = buildTurnPrefixPrompt({
      turnPrefix: prepared.turnPrefix,
      customInstructions: input.customInstructions,
    });
    const prefixResult = await runPart(prefixPrompt, "turn-prefix summary");
    if (prefixResult === null) return null;

    summary = `${historyText}\n\n---\n\n**Turn Context (split turn):**\n\n${prefixResult}`;
  } else {
    const historyPrompt = buildSummaryPrompt({
      history: prepared.history,
      previousSummary: prepared.previousSummary,
      customInstructions: input.customInstructions,
    });
    const historyResult = await runPart(historyPrompt, "summary");
    if (historyResult === null) return null;
    summary = historyResult;
  }

  if (input.signal?.aborted) return null;

  summary += formatFileTags(
    prepared.details.readFiles,
    prepared.details.modifiedFiles,
  );
  const usage = combineUsages(usageParts);

  return {
    summary,
    firstKeptEntryId: prepared.firstKeptEntryId,
    tokensBefore: prepared.tokensBefore,
    details: prepared.details,
    ...(usage ? { usage } : {}),
  };
}
