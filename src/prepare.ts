// The projected-cut and accounting behavior below is adapted from Pi 1.12.0's
// public compaction behavior, with the extension-specific preview, recovery,
// and detail-carry rules required by this extension.

import {
  calculateContextTokens,
  estimateTokens,
  sessionEntryToContextMessages,
} from "@earendil-works/pi-coding-agent";
import type {
  CompactionEntry,
  ProjectedSessionEntry,
  SessionEntry,
} from "@earendil-works/pi-coding-agent";
import { getCurrentSystemMessage } from "@earendil-works/pi-ai";

export const DETAILS_KIND = "pi-customized-compaction" as const;

export type AgentMessage = ProjectedSessionEntry["messages"][number];

export interface PreparedCompactionDetails {
  kind: typeof DETAILS_KIND;
  version: 1;
  readFiles: string[];
  modifiedFiles: string[];
}

export interface PreparedCompaction {
  firstKeptEntryId: string;
  tokensBefore: number;
  previousSummary?: string;
  history: AgentMessage[];
  turnPrefix: AgentMessage[];
  details: PreparedCompactionDetails;
}

export interface PrepareCompactionInput {
  /** The active raw branch, in order. */
  branch: readonly SessionEntry[];
  /** The current projected entries, in order. */
  projectedEntries: readonly ProjectedSessionEntry[];
  effectiveKeep: number;
  /** Persisted entry IDs to preview as omitted without mutating the input. */
  omitIds?: ReadonlySet<string>;
}

const CUT_POINT_ROLES = new Set([
  "user",
  "assistant",
  "bashExecution",
  "custom",
  "branchSummary",
  "compactionSummary",
]);

const TURN_START_ROLES = new Set([
  "user",
  "bashExecution",
  "custom",
  "branchSummary",
  "compactionSummary",
]);

interface LocatedMessage {
  entryIndex: number;
  message: AgentMessage;
}

function isCutPointMessage(message: AgentMessage): boolean {
  return CUT_POINT_ROLES.has(message.role);
}

function isTurnStartMessage(message: AgentMessage): boolean {
  return TURN_START_ROLES.has(message.role);
}

function isProjectedTurnStart(entry: ProjectedSessionEntry): boolean {
  return (
    entry.sourceEntry.type !== "compaction" &&
    entry.messages.some(isTurnStartMessage)
  );
}

function findProjectedTurnStartIndex(
  entries: readonly ProjectedSessionEntry[],
  entryIndex: number,
  startIndex: number,
): number {
  for (let index = entryIndex; index >= startIndex; index--) {
    if (isProjectedTurnStart(entries[index])) return index;
  }
  return -1;
}

function messagesForSummary(
  entries: readonly ProjectedSessionEntry[],
): AgentMessage[] {
  const messages: AgentMessage[] = [];
  for (const entry of entries) {
    if (entry.sourceEntry.type === "compaction") continue;
    for (const message of entry.messages) {
      if (message.role !== "system") messages.push(message);
    }
  }
  return messages;
}

function entryTokens(entry: ProjectedSessionEntry): number {
  let tokens = 0;
  for (const message of entry.messages) tokens += estimateTokens(message);
  return tokens;
}

function hasRecordedOmission(
  branch: readonly SessionEntry[],
  targetId: string,
): boolean {
  let omitted = false;
  for (const entry of branch) {
    if (entry.type === "context_edit" && entry.targetId === targetId) {
      omitted = entry.replacement === null;
    }
  }
  return omitted;
}

function estimateTokensBefore(
  branch: readonly SessionEntry[],
  projectedEntries: readonly ProjectedSessionEntry[],
  omitIds: ReadonlySet<string> | undefined,
): number {
  const located: LocatedMessage[] = [];
  projectedEntries.forEach((entry, entryIndex) => {
    for (const message of entry.messages) located.push({ entryIndex, message });
  });

  let usageLocation: LocatedMessage | undefined;
  let usageTokens = 0;
  for (let index = located.length - 1; index >= 0; index--) {
    const { message } = located[index];
    if (message.role !== "assistant") continue;
    if (message.stopReason === "error" || message.stopReason === "aborted") continue;
    if (!message.usage) continue;
    const tokens = calculateContextTokens(message.usage);
    if (tokens > 0) {
      usageLocation = located[index];
      usageTokens = tokens;
      break;
    }
  }

  const branchIndexById = new Map<string, number>();
  branch.forEach((entry, index) => branchIndexById.set(entry.id, index));

  let latestInvalidatingIndex = -1;
  branch.forEach((entry, index) => {
    if (entry.type === "context_edit" || entry.type === "compaction") {
      latestInvalidatingIndex = index;
    }
  });

  const hasUnrecordedOmission =
    omitIds !== undefined &&
    projectedEntries.some(
      (entry) =>
        omitIds.has(entry.sourceEntry.id) &&
        !hasRecordedOmission(branch, entry.sourceEntry.id),
    );
  const hasPreviewInvalidatingEntry = projectedEntries.some(
    (entry) =>
      (entry.sourceEntry.type === "context_edit" ||
        entry.sourceEntry.type === "compaction") &&
      !branchIndexById.has(entry.sourceEntry.id),
  );

  if (usageLocation) {
    const usageEntryId =
      projectedEntries[usageLocation.entryIndex].sourceEntry.id;
    const usageBranchIndex = branchIndexById.get(usageEntryId);
    if (
      usageBranchIndex !== undefined &&
      usageBranchIndex > latestInvalidatingIndex &&
      !hasUnrecordedOmission &&
      !hasPreviewInvalidatingEntry
    ) {
      let tokens = usageTokens;
      const usageMessageIndex = located.indexOf(usageLocation);
      for (let index = usageMessageIndex + 1; index < located.length; index++) {
        tokens += estimateTokens(located[index].message);
      }
      return tokens;
    }
  }

  const messages = located.map(({ message }) => message);
  const currentSystemMessage = getCurrentSystemMessage(messages);
  let tokens = currentSystemMessage ? estimateTokens(currentSystemMessage) : 0;
  for (const message of messages) {
    if (message.role !== "system") tokens += estimateTokens(message);
  }
  return tokens;
}

function isIntrinsicallyVisible(entry: ProjectedSessionEntry): boolean {
  if (entry.sourceEntry.type === "context_edit") return false;
  return sessionEntryToContextMessages(entry.sourceEntry).length > 0;
}

function isOmitted(entry: ProjectedSessionEntry): boolean {
  return entry.messages.length === 0 && isIntrinsicallyVisible(entry);
}

function validStringList(value: unknown): string[] {
  if (!Array.isArray(value)) return [];
  return value.filter(
    (item): item is string => typeof item === "string" && item.length > 0,
  );
}

function seedFileLists(
  compaction: CompactionEntry | undefined,
  readFiles: Set<string>,
  modifiedFiles: Set<string>,
): void {
  if (!compaction) return;
  const details = compaction.details;
  if (!details || typeof details !== "object" || Array.isArray(details)) return;

  const record = details as Record<string, unknown>;
  const hasOurMarker =
    record.kind === DETAILS_KIND && record.version === 1;
  if (!hasOurMarker && compaction.fromHook) return;

  for (const path of validStringList(record.readFiles)) readFiles.add(path);
  for (const path of validStringList(record.modifiedFiles)) {
    modifiedFiles.add(path);
  }
}

function addFileOperation(
  toolName: unknown,
  args: unknown,
  readFiles: Set<string>,
  modifiedFiles: Set<string>,
): void {
  if (typeof toolName !== "string") return;
  if (!args || typeof args !== "object" || Array.isArray(args)) return;
  const path = (args as Record<string, unknown>).path;
  if (typeof path !== "string" || path.length === 0) return;

  if (toolName === "read") readFiles.add(path);
  else if (toolName === "write" || toolName === "edit") modifiedFiles.add(path);
}

function extractFileOperation(
  message: AgentMessage,
  readFiles: Set<string>,
  modifiedFiles: Set<string>,
): void {
  if (message.role === "toolResult") {
    for (const call of message.nestedCalls?.calls ?? []) {
      addFileOperation(call.name, call.arguments, readFiles, modifiedFiles);
    }
    return;
  }

  if (message.role !== "assistant" || !Array.isArray(message.content)) return;
  for (const block of message.content) {
    if (block.type === "toolCall") {
      addFileOperation(block.name, block.arguments, readFiles, modifiedFiles);
    }
  }
}

export function prepareCompaction({
  branch,
  projectedEntries,
  effectiveKeep,
  omitIds,
}: PrepareCompactionInput): PreparedCompaction | null {
  if (!Number.isFinite(effectiveKeep) || effectiveKeep < 0) return null;
  if (branch.at(-1)?.type === "compaction") return null;

  const effectiveEntries: ProjectedSessionEntry[] = projectedEntries.map(
    (entry) =>
      omitIds?.has(entry.sourceEntry.id)
        ? { sourceEntry: entry.sourceEntry, messages: [] }
        : entry,
  );

  let previousCompactionIndex = -1;
  let previousCompaction: CompactionEntry | undefined;
  let previousSummary: string | undefined;
  for (let index = effectiveEntries.length - 1; index >= 0; index--) {
    const entry = effectiveEntries[index];
    if (entry.sourceEntry.type !== "compaction") continue;
    const visibleSummary = entry.messages.some(
      (message) =>
        message.role === "compactionSummary" &&
        typeof message.summary === "string" &&
        message.summary.length > 0,
    );
    if (!visibleSummary) continue;
    previousCompactionIndex = index;
    previousCompaction = entry.sourceEntry;
    previousSummary = entry.sourceEntry.summary;
    break;
  }

  const scanStart = previousCompactionIndex + 1;
  if (scanStart >= effectiveEntries.length) return null;

  const candidateIndices: number[] = [];
  for (let index = scanStart; index < effectiveEntries.length; index++) {
    const entry = effectiveEntries[index];
    if (entry.sourceEntry.type === "compaction") continue;
    if (entry.messages.some(isCutPointMessage)) candidateIndices.push(index);
  }
  if (candidateIndices.length === 0) return null;

  let accumulatedTokens = 0;
  let budgetReached = false;
  let cutIndex = candidateIndices[0];
  for (let index = effectiveEntries.length - 1; index >= scanStart; index--) {
    const tokens = entryTokens(effectiveEntries[index]);
    if (tokens === 0) continue;
    accumulatedTokens += tokens;
    if (accumulatedTokens >= effectiveKeep) {
      budgetReached = true;
      cutIndex =
        candidateIndices.find((candidate) => candidate >= index) ??
        candidateIndices[candidateIndices.length - 1];
      break;
    }
  }

  if (budgetReached) {
    const suffix = effectiveEntries.slice(cutIndex + 1);
    const omittedSuffixIds = new Set(
      suffix.filter(isOmitted).map((entry) => entry.sourceEntry.id),
    );
    const hasExternalReplacement = suffix.some((entry) => {
      const source = entry.sourceEntry;
      return (
        source.type === "context_edit" &&
        source.replacement !== null &&
        !omittedSuffixIds.has(source.targetId)
      );
    });
    const isRecoveryOmissionSuffix =
      !hasExternalReplacement &&
      suffix.some(
        (entry) =>
          entry.sourceEntry.type === "message" &&
          entry.sourceEntry.message.role === "assistant" &&
          isOmitted(entry),
      ) &&
      suffix.every(
        (entry) =>
          entry.sourceEntry.type !== "compaction" &&
          (!isIntrinsicallyVisible(entry) || isOmitted(entry)),
      );

    if (isRecoveryOmissionSuffix) cutIndex++;
  }

  while (cutIndex > scanStart) {
    const previous = effectiveEntries[cutIndex - 1];
    if (previous.sourceEntry.type === "compaction" || previous.messages.length > 0) {
      break;
    }
    cutIndex--;
  }

  const cutEntry = effectiveEntries[cutIndex];
  if (!cutEntry) return null;

  const startsTurn = isProjectedTurnStart(cutEntry);
  const turnStartIndex = startsTurn
    ? -1
    : findProjectedTurnStartIndex(effectiveEntries, cutIndex, scanStart);
  const isSplitTurn = !startsTurn && turnStartIndex >= 0;
  const historyEnd = isSplitTurn ? turnStartIndex : cutIndex;

  const history = messagesForSummary(
    effectiveEntries.slice(scanStart, historyEnd),
  );
  const turnPrefix = isSplitTurn
    ? messagesForSummary(effectiveEntries.slice(turnStartIndex, cutIndex))
    : [];

  if (history.length === 0 && turnPrefix.length === 0) return null;

  const firstKeptEntryId = cutEntry.sourceEntry.id;
  const branchIds = new Set(branch.map((entry) => entry.id));
  if (!branchIds.has(firstKeptEntryId)) return null;

  const readFiles = new Set<string>();
  const modifiedFiles = new Set<string>();
  seedFileLists(previousCompaction, readFiles, modifiedFiles);
  for (const message of [...history, ...turnPrefix]) {
    extractFileOperation(message, readFiles, modifiedFiles);
  }
  for (const path of modifiedFiles) readFiles.delete(path);

  return {
    firstKeptEntryId,
    tokensBefore: estimateTokensBefore(branch, effectiveEntries, omitIds),
    previousSummary,
    history,
    turnPrefix,
    details: {
      kind: DETAILS_KIND,
      version: 1,
      readFiles: [...readFiles].sort(),
      modifiedFiles: [...modifiedFiles].sort(),
    },
  };
}
