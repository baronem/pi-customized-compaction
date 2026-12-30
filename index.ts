import { join } from "node:path";
import { isContextOverflow } from "@earendil-works/pi-ai";
import type { Api, Model, ModelThinkingLevel } from "@earendil-works/pi-ai";
import type {
  CompactionEntryDraft,
  ExtensionAPI,
  ExtensionContext,
  ExtensionFactory,
  ProjectedSessionEntry,
  SessionBeforeCompactResult,
  SessionBoundaryDraft,
  SessionEntry,
  TurnEndEvent,
  TurnEndEventResult,
} from "@earendil-works/pi-coding-agent";
import { buildSessionProjection, getAgentDir } from "@earendil-works/pi-coding-agent";
import { ensureExampleSettings, loadConfig, nativeAutoDisabled, setupWarnings } from "./src/config.ts";
import { createSummaryFailureLogger, summaryFailureLogPath } from "./src/error-log.ts";
import { derivePolicy } from "./src/policy.ts";
import { DETAILS_KIND, prepareCompaction } from "./src/prepare.ts";
import { summarizeCompaction } from "./src/summarize.ts";

export interface CustomizedCompactionOptions {
  /**
   * SDK/test-only config path injection. Production sessions omit this and
   * read join(getAgentDir(), "pi-customized-compaction", "settings.json") on session_start.
   */
  configPath?: string;
}

type LoadedConfig = Awaited<ReturnType<typeof loadConfig>>;
type Policy = NonNullable<ReturnType<typeof derivePolicy>>;
type PreparedCompaction = NonNullable<ReturnType<typeof prepareCompaction>>;
type SummaryResult = Awaited<ReturnType<typeof summarizeCompaction>>;
type AssistantMessageLike = Extract<TurnEndEvent["message"], { role: "assistant" }>;

export interface PendingRecoveryMarker {
  kind: "pending";
  failedEntryId: string;
  firstKeptEntryId: string;
  summary: string;
}

type RecoveryMarker =
  | { kind: "idle" }
  | PendingRecoveryMarker
  | { kind: "spent" };

interface SessionState {
  config: LoadedConfig | null;
  configError: string | null;
  setupSignatures: Set<string>;
  idlePrecheckInFlight: boolean;
  activeOperation: string | null;
  recovery: RecoveryMarker;
}

function freshState(): SessionState {
  return {
    config: null,
    configError: null,
    setupSignatures: new Set(),
    idlePrecheckInFlight: false,
    activeOperation: null,
    recovery: { kind: "idle" },
  };
}

function safeErrorMessage(error: unknown): string {
  const raw = error instanceof Error ? error.message : String(error);
  const oneLine = raw.replace(/\s+/g, " ").trim();
  return (oneLine || "unknown error").slice(0, 500);
}

function diagnose(ctx: ExtensionContext, message: string, level: "info" | "warning" | "error" = "info"): void {
  if (ctx.mode === "tui") {
    ctx.ui.notify(message, level);
  } else {
    try {
      process.stderr.write(`[pi-customized-compaction] ${message}\n`);
    } catch {
      // Diagnostics must never break compaction or prompt handling.
    }
  }
}

function isUsableModel(model: Model<Api> | undefined): model is Model<Api> {
  return !!model && Number.isFinite(model.contextWindow) && model.contextWindow > 0;
}

function modelLabel(model: { provider: string; id: string }): string {
  return `${model.provider}/${model.id}`;
}

function isPersistedEntryId(id: string, branch: readonly SessionEntry[]): boolean {
  return branch.some((entry) => entry.id === id);
}

function isPersistedKeptEntry(result: NonNullable<SummaryResult>, branch: readonly SessionEntry[]): boolean {
  return isPersistedEntryId(result.firstKeptEntryId, branch);
}

function isOurCompactionDetails(details: unknown): boolean {
  if (!details || typeof details !== "object" || Array.isArray(details)) return false;
  const record = details as Record<string, unknown>;
  return record.kind === DETAILS_KIND && record.version === 1;
}

function latestContextEditIsOmission(
  targetId: string,
  entries: readonly (SessionEntry | SessionBoundaryDraft)[],
): boolean {
  let omitted = false;
  for (const entry of entries) {
    if (entry.type === "context_edit" && entry.targetId === targetId) {
      omitted = entry.replacement === null;
    }
  }
  return omitted;
}

function compactionDraft(result: NonNullable<SummaryResult>): CompactionEntryDraft {
  return {
    type: "compaction",
    summary: result.summary,
    firstKeptEntryId: result.firstKeptEntryId,
    ...(result.details !== undefined ? { details: result.details } : {}),
    ...(result.usage ? { usage: result.usage } : {}),
  };
}

// Pi 1.12.0 tags selectable virtual catalog models with this public `api`
// value. Use the exposed model field rather than a private Pi predicate.
const VIRTUAL_MODEL_API = "pi-virtual";

/**
 * For turn boundaries, a physical selection's own metadata governs the policy
 * window, even if it was changed while the reply was in flight. Only a virtual
 * selection resolves its window from the physical reply model recorded by the
 * assistant, through the registry. The documented assistant `provider`/`model`
 * pair is authoritative; `responseModel` is a same-provider alias and neither
 * field is split on slashes. No request or router call is made for this lookup.
 */
export function turnPolicyModel(
  registry: Pick<ExtensionContext["modelRegistry"], "find"> | undefined,
  selected: Model<Api> | undefined,
  assistant: Pick<AssistantMessageLike, "provider" | "model" | "responseModel">,
): Model<Api> | undefined {
  if (!selected) return undefined;
  if (selected.api !== VIRTUAL_MODEL_API) {
    return isUsableModel(selected) ? selected : undefined;
  }

  const findUsablePhysical = (provider: string, id: string): Model<Api> | undefined => {
    if (!registry || !provider || !id) return undefined;
    try {
      const found = registry.find(provider, id);
      return isUsableModel(found) && found.api !== VIRTUAL_MODEL_API ? found : undefined;
    } catch {
      return undefined;
    }
  };

  const dispatched = findUsablePhysical(assistant.provider, assistant.model);
  if (dispatched) return dispatched;

  if (assistant.responseModel && assistant.responseModel !== assistant.model) {
    const reported = findUsablePhysical(assistant.provider, assistant.responseModel);
    if (reported) return reported;
  }

  return isUsableModel(selected) ? selected : undefined;
}

export function isPendingRepairVisible(
  branch: readonly SessionEntry[],
  pending: PendingRecoveryMarker,
  contextEntries: readonly ProjectedSessionEntry[],
): boolean {
  const failedIndex = branch.findIndex((entry) => entry.id === pending.failedEntryId);
  if (failedIndex < 0) return false;

  let ownCompaction: Extract<SessionEntry, { type: "compaction" }> | undefined;
  let ownIndex = -1;
  for (let index = 0; index < branch.length; index++) {
    const entry = branch[index];
    if (entry.type === "compaction") {
      ownCompaction = entry;
      ownIndex = index;
    }
  }
  if (!ownCompaction || ownIndex <= failedIndex) return false;
  if (ownCompaction.firstKeptEntryId !== pending.firstKeptEntryId) return false;
  if (ownCompaction.summary !== pending.summary) return false;
  if (!isOurCompactionDetails(ownCompaction.details)) return false;

  // The failed assistant must be effectively omitted by the latest edit on
  // the committed branch, not merely hidden by an older draft or compaction.
  if (!latestContextEditIsOmission(pending.failedEntryId, branch)) return false;
  const projectedFailed = contextEntries.find(
    (entry) => entry.sourceEntry.id === pending.failedEntryId,
  );
  if (projectedFailed && projectedFailed.messages.length > 0) return false;

  // Our pending compaction itself must be the visible checkpoint in the
  // active projection, rather than an older compaction hidden by a foreign one.
  const projectedCompaction = contextEntries.find(
    (entry) => entry.sourceEntry.id === ownCompaction.id,
  );
  if (!projectedCompaction) return false;
  return projectedCompaction.messages.some(
    (message) =>
      message.role === "compactionSummary" &&
      message.summary === pending.summary,
  );
}

export function createCustomizedCompaction(options: CustomizedCompactionOptions = {}): ExtensionFactory {
  return (pi: ExtensionAPI) => {
    const states = new Map<string, SessionState>();
    let operationSequence = 0;

    const resolveConfigPath = (): string =>
      options.configPath ?? join(getAgentDir(), "pi-customized-compaction", "settings.json");

    const stateFor = (ctx: ExtensionContext): SessionState => {
      const sessionId = ctx.sessionManager.getSessionId();
      let state = states.get(sessionId);
      if (!state) {
        state = freshState();
        states.set(sessionId, state);
      }
      return state;
    };

    const beginOperation = (state: SessionState, kind: string): string | null => {
      if (state.activeOperation) return null;
      const token = `${kind}:${++operationSequence}`;
      state.activeOperation = token;
      return token;
    };

    const endOperation = (state: SessionState, token: string): void => {
      if (state.activeOperation === token) state.activeOperation = null;
    };

    const nativeAutoIsDisabled = (): boolean => {
      try {
        return nativeAutoDisabled(pi.getSettings());
      } catch {
        return false;
      }
    };

    const checkSetup = (ctx: ExtensionContext, state: SessionState, model: Model<Api> | undefined): void => {
      let warnings: string[];
      try {
        warnings = setupWarnings(pi.getSettings(), model);
      } catch (error) {
        diagnose(ctx, `Customized compaction setup check failed: ${safeErrorMessage(error)}`, "warning");
        return;
      }
      const current = new Set(warnings);
      for (const signature of [...state.setupSignatures]) {
        if (!current.has(signature)) state.setupSignatures.delete(signature);
      }
      for (const warning of warnings) {
        if (!state.setupSignatures.has(warning)) {
          state.setupSignatures.add(warning);
          diagnose(ctx, warning, "warning");
        }
      }
    };

    const currentSelection = (ctx: ExtensionContext): { model: Model<Api>; level: ModelThinkingLevel } | null => {
      const model = ctx.model;
      if (!model) return null;
      let level: string = ctx.thinkingLevel ?? "off";
      if (!ctx.thinkingLevel) {
        try {
          level = pi.getThinkingLevel();
        } catch {
          level = "off";
        }
      }
      return { model, level: level as ModelThinkingLevel };
    };

    const runSummary = async (
      ctx: ExtensionContext,
      config: LoadedConfig,
      policy: Policy,
      prepared: PreparedCompaction,
      callOptions: { customInstructions?: string; signal?: AbortSignal } = {},
    ): Promise<SummaryResult> => {
      const current = currentSelection(ctx);
      if (!current) {
        throw new Error("No current model is selected for compaction summary generation.");
      }
      const dedicated =
        config.summary.model === "current"
          ? undefined
          : { model: config.summary.model, level: config.summary.thinkingLevel };
      return summarizeCompaction({
        prepared,
        current,
        ...(dedicated ? { dedicated } : {}),
        summaryWindowNeeded: policy.summaryWindowNeeded,
        ...(callOptions.customInstructions !== undefined
          ? { customInstructions: callOptions.customInstructions }
          : {}),
        ...(callOptions.signal ? { signal: callOptions.signal } : {}),
        request: (model, context, requestOptions) =>
          ctx.modelRegistry.streamSimple(model, context, requestOptions).result(),
        notify: (message) => diagnose(ctx, message, "warning"),
        logSummaryFailure: createSummaryFailureLogger(
          summaryFailureLogPath(resolveConfigPath()),
        ),
      });
    };

    const policyFor = (config: LoadedConfig, model: Model<Api>): Policy | null =>
      derivePolicy(config.contextWindowBands, model.contextWindow);

    const handleAutomaticTurnEnd = async (
      event: TurnEndEvent,
      ctx: ExtensionContext,
      state: SessionState,
      assistant: AssistantMessageLike,
    ): Promise<TurnEndEventResult | undefined> => {
      if (!nativeAutoIsDisabled()) return undefined;
      if (!state.config) return undefined;
      if (event.entries.some((entry) => entry.type === "compaction")) return undefined;

      const policyModel = turnPolicyModel(ctx.modelRegistry, ctx.model, assistant);
      if (!policyModel) return undefined;
      const policy = policyFor(state.config, policyModel);
      if (!policy) return undefined;

      const token = beginOperation(state, "automatic");
      if (!token) return undefined;
      try {
        if (ctx.signal?.aborted) return undefined;
        const branch = ctx.sessionManager.getBranch();
        const prepared = prepareCompaction({
          branch,
          projectedEntries: event.context.contextEntries,
          effectiveKeep: policy.effectiveKeep,
        });
        if (!prepared) return undefined;
        if (prepared.tokensBefore <= policy.compactionThreshold) return undefined;
        if (!isPersistedEntryId(prepared.firstKeptEntryId, branch)) {
          diagnose(
            ctx,
            `Automatic customized compaction discarded: kept entry ${prepared.firstKeptEntryId} is not a persisted branch entry.`,
            "warning",
          );
          return undefined;
        }
        if (ctx.signal?.aborted) return undefined;

        const result = await runSummary(ctx, state.config, policy, prepared, { signal: ctx.signal });
        if (!result) return undefined;
        if (ctx.signal?.aborted) return undefined;
        if (!nativeAutoIsDisabled()) return undefined;
        if (!isPersistedKeptEntry(result, branch)) {
          diagnose(
            ctx,
            `Automatic customized compaction discarded: kept entry ${result.firstKeptEntryId} is not a persisted branch entry.`,
            "warning",
          );
          return undefined;
        }
        return { entries: [...event.entries, compactionDraft(result)] };
      } catch (error) {
        if (!ctx.signal?.aborted) {
          diagnose(ctx, `Automatic customized compaction failed: ${safeErrorMessage(error)}`, "error");
        }
        return undefined;
      } finally {
        endOperation(state, token);
      }
    };

    const handleOverflowTurnEnd = async (
      event: TurnEndEvent,
      ctx: ExtensionContext,
      state: SessionState,
      assistant: AssistantMessageLike,
    ): Promise<TurnEndEventResult | undefined> => {
      if (!nativeAutoIsDisabled()) return undefined;
      if (state.recovery.kind !== "idle") return undefined;
      if (!state.config) return undefined;
      if (event.entries.some((entry) => entry.type === "compaction")) return undefined;

      const policyModel = turnPolicyModel(ctx.modelRegistry, ctx.model, assistant);
      if (!policyModel) return undefined;
      if (!isContextOverflow(assistant, policyModel.contextWindow)) return undefined;
      const policy = policyFor(state.config, policyModel);
      if (!policy) return undefined;

      const token = beginOperation(state, "overflow");
      if (!token) return undefined;
      try {
        if (ctx.signal?.aborted) return undefined;
        const branch = ctx.sessionManager.getBranch();
        const omitIds = new Set<string>([event.messageEntryId, ...event.toolResultEntryIds].filter(Boolean));
        const projectedEntries: ProjectedSessionEntry[] = event.context.contextEntries.map((entry) =>
          omitIds.has(entry.sourceEntry.id) ? { ...entry, messages: [] } : entry,
        );

        const prepared = prepareCompaction({
          branch,
          projectedEntries,
          effectiveKeep: policy.effectiveKeep,
          omitIds,
        });
        if (!prepared) return undefined;
        if (!isPersistedEntryId(prepared.firstKeptEntryId, branch)) {
          diagnose(
            ctx,
            `Context-overflow recovery discarded: kept entry ${prepared.firstKeptEntryId} is not a persisted branch entry.`,
            "warning",
          );
          return undefined;
        }
        if (ctx.signal?.aborted) return undefined;

        const result = await runSummary(ctx, state.config, policy, prepared, { signal: ctx.signal });
        if (!result) return undefined;
        if (ctx.signal?.aborted) return undefined;
        if (!nativeAutoIsDisabled()) return undefined;
        if (!isPersistedKeptEntry(result, branch)) {
          diagnose(
            ctx,
            `Context-overflow recovery discarded: kept entry ${result.firstKeptEntryId} is not a persisted branch entry.`,
            "warning",
          );
          return undefined;
        }

        const omittedToAdd = [...omitIds].filter(
          (id) => !latestContextEditIsOmission(id, [...branch, ...event.entries]),
        );
        state.recovery = {
          kind: "pending",
          failedEntryId: event.messageEntryId,
          firstKeptEntryId: result.firstKeptEntryId,
          summary: result.summary,
        };
        return {
          entries: [
            ...event.entries,
            ...omittedToAdd.map((targetId) => ({
              type: "context_edit" as const,
              targetId,
              replacement: null,
            })),
            compactionDraft(result),
          ],
        };
      } catch (error) {
        if (!ctx.signal?.aborted) {
          diagnose(
            ctx,
            `Context-overflow recovery compaction failed; the original error is left unchanged: ${safeErrorMessage(error)}`,
            "error",
          );
        }
        return undefined;
      } finally {
        endOperation(state, token);
      }
    };

    pi.on("session_start", async (_event, ctx) => {
      const sessionId = ctx.sessionManager.getSessionId();
      const state = freshState();
      states.set(sessionId, state);

      const configPath = resolveConfigPath();
      try {
        const example = await ensureExampleSettings(configPath);
        if (example.error) {
          diagnose(
            ctx,
            `Could not create example customized compaction settings at ${example.path}: ${example.error}. The active policy file will still be loaded if readable.`,
            "warning",
          );
        }
      } catch (error) {
        diagnose(
          ctx,
          `Could not create example customized compaction settings next to ${configPath}: ${safeErrorMessage(error)}. The active policy file will still be loaded if readable.`,
          "warning",
        );
      }
      try {
        state.config = await loadConfig(configPath, ctx.modelRegistry);
        state.configError = null;
      } catch (error) {
        state.config = null;
        state.configError = safeErrorMessage(error);
        diagnose(ctx, `Customized compaction config error in ${configPath}: ${state.configError}`, "error");
      }
      checkSetup(ctx, state, ctx.model);
    });

    pi.on("model_select", async (event, ctx) => {
      checkSetup(ctx, stateFor(ctx), event.model ?? ctx.model);
    });

    pi.on("session_before_compact", async (event, ctx): Promise<SessionBeforeCompactResult | undefined> => {
      if (event.reason !== "manual") return undefined;

      const state = stateFor(ctx);
      const token = beginOperation(state, "manual");
      if (!token) {
        diagnose(ctx, "Customized compaction cancelled: another compaction summary is already in progress.", "warning");
        return { cancel: true };
      }

      try {
        if (!state.config) {
          diagnose(
            ctx,
            `Customized compaction unavailable: ${state.configError ?? "configuration has not loaded."}`,
            "error",
          );
          return { cancel: true };
        }

        const policyModel = isUsableModel(ctx.model) ? ctx.model : undefined;
        if (!policyModel) {
          diagnose(
            ctx,
            "Customized compaction cancelled: no usable model with a positive context window is selected.",
            "error",
          );
          return { cancel: true };
        }
        const policy = policyFor(state.config, policyModel);
        if (!policy) {
          diagnose(
            ctx,
            `Customized compaction cancelled: could not derive a policy for ${modelLabel(policyModel)}.`,
            "error",
          );
          return { cancel: true };
        }

        if (event.signal.aborted) return { cancel: true };
        const branch = event.branchEntries;
        const projectedEntries = buildSessionProjection(branch).entries;
        const prepared = prepareCompaction({
          branch,
          projectedEntries,
          effectiveKeep: policy.effectiveKeep,
        });
        if (!prepared) {
          diagnose(
            ctx,
            "Customized compaction cancelled: there is no history outside the configured retention budget to summarize.",
            "warning",
          );
          return { cancel: true };
        }
        if (!isPersistedEntryId(prepared.firstKeptEntryId, branch)) {
          diagnose(
            ctx,
            `Customized compaction cancelled: kept entry ${prepared.firstKeptEntryId} is not a persisted branch entry.`,
            "error",
          );
          return { cancel: true };
        }
        if (event.signal.aborted) return { cancel: true };

        const result = await runSummary(ctx, state.config, policy, prepared, {
          signal: event.signal,
          ...(event.customInstructions !== undefined ? { customInstructions: event.customInstructions } : {}),
        });
        if (!result) return { cancel: true };
        if (event.signal.aborted) return { cancel: true };
        if (state.idlePrecheckInFlight && !nativeAutoIsDisabled()) return { cancel: true };
        if (!isPersistedKeptEntry(result, branch)) {
          diagnose(
            ctx,
            `Customized compaction cancelled: kept entry ${result.firstKeptEntryId} is not a persisted branch entry.`,
            "error",
          );
          return { cancel: true };
        }
        return { compaction: result };
      } catch (error) {
        if (!event.signal.aborted) {
          diagnose(ctx, `Customized compaction failed: ${safeErrorMessage(error)}`, "error");
        }
        return { cancel: true };
      } finally {
        endOperation(state, token);
      }
    });

    pi.on("input", async (event, ctx) => {
      if (event.streamingBehavior !== undefined) return;
      if (!ctx.isIdle()) return;

      const state = stateFor(ctx);
      if (state.idlePrecheckInFlight || state.activeOperation) return;
      if (!nativeAutoIsDisabled()) return;
      if (!state.config) return;

      const policyModel = isUsableModel(ctx.model) ? ctx.model : undefined;
      if (!policyModel) return;
      const policy = policyFor(state.config, policyModel);
      if (!policy) return;

      let thresholdCrossed = false;
      try {
        const branch = ctx.sessionManager.getBranch();
        const prepared = prepareCompaction({
          branch,
          projectedEntries: buildSessionProjection(branch).entries,
          effectiveKeep: policy.effectiveKeep,
        });
        thresholdCrossed = !!prepared && prepared.tokensBefore > policy.compactionThreshold;
      } catch {
        return;
      }
      if (!thresholdCrossed) return;

      state.idlePrecheckInFlight = true;
      try {
        await new Promise<void>((resolve) => {
          let settled = false;
          const done = () => {
            if (!settled) {
              settled = true;
              resolve();
            }
          };
          try {
            ctx.compact({
              onComplete: () => done(),
              onError: () => done(),
            });
          } catch {
            done();
          }
        });
      } finally {
        state.idlePrecheckInFlight = false;
      }
    });

    pi.on("before_agent_start", async (_event, ctx) => {
      stateFor(ctx).recovery = { kind: "idle" };
    });

    pi.on("turn_start", async (_event, ctx) => {
      const state = stateFor(ctx);
      if (state.recovery.kind === "pending") state.recovery = { kind: "spent" };
    });

    pi.on("turn_end", async (event, ctx) => {
      if (event.message.role !== "assistant") return;
      const assistant = event.message;
      const state = stateFor(ctx);

      if (assistant.stopReason === "error") {
        return handleOverflowTurnEnd(event, ctx, state, assistant);
      }
      if (event.outcome !== "completed" || assistant.stopReason === "aborted") return;
      return handleAutomaticTurnEnd(event, ctx, state, assistant);
    });

    pi.on("agent_before_settle", async (event, ctx) => {
      const state = stateFor(ctx);
      if (state.recovery.kind !== "pending") return;
      if (!nativeAutoIsDisabled()) return;
      if (event.outcome === "aborted" || ctx.signal?.aborted) return;
      if (!event.context.canContinue) return;
      if (
        !isPendingRepairVisible(
          ctx.sessionManager.getBranch(),
          state.recovery,
          event.context.contextEntries,
        )
      ) {
        return;
      }
      state.recovery = { kind: "spent" };
      return { continue: true };
    });

    pi.on("agent_settled", async (_event, ctx) => {
      stateFor(ctx).recovery = { kind: "idle" };
    });

    pi.on("session_shutdown", async (_event, ctx) => {
      states.delete(ctx.sessionManager.getSessionId());
    });
  };
}

export default createCustomizedCompaction();
