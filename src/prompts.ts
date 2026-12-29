/**
 * Summary prompts and standalone request construction.
 *
 * The system prompt and baseline report wording are adapted from Pi 1.12.0's
 * compaction implementation (core/compaction/utils.js and compaction.js),
 * with the user-steering report sections and update rules from this extension's
 * implementation plan.
 */
import {
  convertToLlm,
  serializeConversation,
} from "@earendil-works/pi-coding-agent";
import type { Context } from "@earendil-works/pi-ai";

export type SummarizationMessages = Parameters<typeof convertToLlm>[0];

/** Verbatim Pi 1.12.0 summarization system prompt. */
export const SUMMARY_SYSTEM_PROMPT = `You are a context summarization assistant. Your task is to read a conversation between a user and an AI assistant, then produce a structured summary following the exact format specified.

Do NOT continue the conversation. Do NOT respond to any questions in the conversation. ONLY output the structured summary.`;

const PREFERENCES_AND_STEERING_SECTIONS = `## Constraints
- [Binding requirements mentioned by the user, or "(none)"]

## Preferences
- [Ways the user would rather have the work or communication handled, or "(none)"]

## User Steering & Corrections
- [Feedback the user gave in response to something the assistant actually said or did. Include corrections to facts or approach, and requests to change behavior, workflow, tone, writing style, or level of detail even if nothing was objectively wrong. State what to do differently and preserve its scope. Exclude initial instructions and follow-on requests that merely advance the task. Or "(none)" if there was no such feedback.]`;

export const INITIAL_SUMMARY_INSTRUCTIONS = `The messages above are a conversation to summarize. Create a structured context checkpoint summary that another LLM will use to continue the work.

Use this EXACT format:

## Goal
[What is the user trying to accomplish? Can be multiple items if the session covers different tasks.]

${PREFERENCES_AND_STEERING_SECTIONS}

## Progress
### Done
- [x] [Completed tasks/changes]

### In Progress
- [ ] [Current work]

### Blocked
- [Issues preventing progress, if any]

## Key Decisions
- **[Decision]**: [Brief rationale]

## Next Steps
1. [Ordered list of what should happen next]

## Critical Context
- [Any data, examples, or references needed to continue]
- [Or "(none)" if not applicable]

Keep each section concise. Preserve exact file paths, function names, and error messages.`;

export const UPDATE_SUMMARY_INSTRUCTIONS = `The messages above are NEW conversation messages to incorporate into the existing summary provided in <previous-summary> tags.

Update the existing structured summary with new information. RULES:
- PRESERVE all existing information from the previous summary
- ADD new progress, decisions, and context from the new messages
- UPDATE the Progress section: move items from "In Progress" to "Done" when completed
- UPDATE "Next Steps" based on what was accomplished
- PRESERVE exact file paths, function names, and error messages
- If something is no longer relevant, you may remove it
- Preserve still-relevant constraints, preferences, and reactive user feedback. Add new feedback that qualifies, replace superseded guidance, and do not broaden a one-off correction into a standing preference.

Use this EXACT format:

## Goal
[Preserve existing goals, add new ones if the task expanded]

${PREFERENCES_AND_STEERING_SECTIONS}

## Progress
### Done
- [x] [Include previously done items AND newly completed items]

### In Progress
- [ ] [Current work - update based on progress]

### Blocked
- [Current blockers - remove if resolved]

## Key Decisions
- **[Decision]**: [Brief rationale] (preserve all previous, add new)

## Next Steps
1. [Update based on current state]

## Critical Context
- [Preserve important context, add new if needed]

Keep each section concise. Preserve exact file paths, function names, and error messages.`;

/** Pi 1.12.0's split-turn prefix instructions, unchanged. */
export const TURN_PREFIX_SUMMARY_INSTRUCTIONS = `The messages above are earlier context from an ongoing conversation. Later messages are stored separately and do not need to be reconstructed.

Create a concise checkpoint of the user's request and the progress shown above. This checkpoint will be placed before the later messages so the conversation can continue with the necessary context.

## Original Request
[What did the user ask for?]

## Progress So Far
- [Key decisions and work completed in these messages]

## Context Needed to Continue
- [Information from these messages needed to understand the later work]

Only summarize information explicitly present above. Do not infer or recreate later messages.`;

function serialize(messages: SummarizationMessages): string {
  return serializeConversation(convertToLlm(messages));
}

function withFocus(prompt: string, customInstructions?: string): string {
  return customInstructions
    ? `${prompt}\n\nAdditional focus: ${customInstructions}`
    : prompt;
}

export interface SummaryPromptOptions {
  history: SummarizationMessages;
  previousSummary?: string;
  customInstructions?: string;
}

/**
 * Build the single user-message text for a conversation (or update) summary.
 */
export function buildSummaryPrompt(options: SummaryPromptOptions): string {
  const { history, previousSummary, customInstructions } = options;
  const serializedHistory = serialize(history);
  let prompt = `<conversation>\n${serializedHistory}\n</conversation>\n\n`;

  if (previousSummary) {
    prompt += `<previous-summary>\n${previousSummary}\n</previous-summary>\n\n`;
    prompt += UPDATE_SUMMARY_INSTRUCTIONS;
  } else {
    prompt += INITIAL_SUMMARY_INSTRUCTIONS;
  }

  return withFocus(prompt, customInstructions);
}

export interface TurnPrefixPromptOptions {
  turnPrefix: SummarizationMessages;
  customInstructions?: string;
}

/**
 * Build the single user-message text for a split-turn prefix summary.
 */
export function buildTurnPrefixPrompt(options: TurnPrefixPromptOptions): string {
  const { turnPrefix, customInstructions } = options;
  const serializedPrefix = serialize(turnPrefix);
  const prompt = `# Conversation\n${serializedPrefix}\n\n# Instructions\n${TURN_PREFIX_SUMMARY_INSTRUCTIONS}`;
  return withFocus(prompt, customInstructions);
}

/**
 * Wrap one user prompt as a standalone summarization request: just the fixed
 * system instruction and one user text message, with no session prompt or tools.
 */
export function createSummaryContext(promptText: string): Context {
  return {
    systemPrompt: SUMMARY_SYSTEM_PROMPT,
    messages: [
      {
        role: "user",
        content: [{ type: "text", text: promptText }],
        timestamp: Date.now(),
      },
    ],
  };
}
