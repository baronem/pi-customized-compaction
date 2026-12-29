import test from "node:test";
import assert from "node:assert/strict";
import {
  buildSummaryPrompt,
  buildTurnPrefixPrompt,
  createSummaryContext,
  INITIAL_SUMMARY_INSTRUCTIONS,
  SUMMARY_SYSTEM_PROMPT,
  TURN_PREFIX_SUMMARY_INSTRUCTIONS,
  UPDATE_SUMMARY_INSTRUCTIONS,
} from "../src/prompts.ts";

type SummarizationMessages = Parameters<typeof buildSummaryPrompt>[0]["history"];

function messages(): SummarizationMessages {
  return [
    { role: "user", content: "Older user request marker", timestamp: 1 },
    {
      role: "assistant",
      content: [{ type: "text", text: "Older assistant reply marker" }],
      api: "openai-completions",
      provider: "test",
      model: "chat",
      usage: {
        input: 10,
        output: 5,
        cacheRead: 0,
        cacheWrite: 0,
        totalTokens: 15,
        cost: {
          input: 0,
          output: 0,
          cacheRead: 0,
          cacheWrite: 0,
          total: 0,
        },
      },
      stopReason: "stop",
      timestamp: 2,
    },
    {
      role: "custom",
      customType: "fixture",
      content: "Custom injected marker",
      display: false,
      timestamp: 3,
    },
  ] as unknown as SummarizationMessages;
}

function prefixMessages(): SummarizationMessages {
  return [
    { role: "user", content: "Prefix user marker", timestamp: 1 },
  ] as unknown as SummarizationMessages;
}

const STEERING_SECTION = `## User Steering & Corrections
- [Feedback the user gave in response to something the assistant actually said or did. Include corrections to facts or approach, and requests to change behavior, workflow, tone, writing style, or level of detail even if nothing was objectively wrong. State what to do differently and preserve its scope. Exclude initial instructions and follow-on requests that merely advance the task. Or "(none)" if there was no such feedback.]`;

const CONSTRAINTS_SECTION = `## Constraints
- [Binding requirements mentioned by the user, or "(none)"]`;

const PREFERENCES_SECTION = `## Preferences
- [Ways the user would rather have the work or communication handled, or "(none)"]`;

test("system prompt is Pi 1.12.0 verbatim", () => {
  assert.equal(
    SUMMARY_SYSTEM_PROMPT,
    `You are a context summarization assistant. Your task is to read a conversation between a user and an AI assistant, then produce a structured summary following the exact format specified.

Do NOT continue the conversation. Do NOT respond to any questions in the conversation. ONLY output the structured summary.`,
  );
});

test("initial summary prompt wraps serialized conversation and includes new report sections", () => {
  const prompt = buildSummaryPrompt({ history: messages() });

  assert.ok(prompt.startsWith("<conversation>\n"));
  assert.ok(prompt.includes("[User]: Older user request marker"));
  assert.ok(prompt.includes("[Assistant]: Older assistant reply marker"));
  assert.ok(prompt.includes("[User]: Custom injected marker"));
  assert.ok(prompt.includes("</conversation>\n\n"));
  assert.equal(prompt.includes("<previous-summary>"), false);
  assert.equal(prompt.includes("Constraints & Preferences"), false);
  assert.equal(prompt.includes("{PREFERENCES_AND_STEERING_SECTIONS}"), false);
  assert.ok(prompt.includes(INITIAL_SUMMARY_INSTRUCTIONS));
  assert.ok(prompt.includes("## Goal"));
  assert.ok(prompt.includes(CONSTRAINTS_SECTION));
  assert.ok(prompt.includes(PREFERENCES_SECTION));
  assert.ok(prompt.includes(STEERING_SECTION));
  assert.ok(prompt.includes("## Progress"));
  assert.ok(prompt.includes("## Key Decisions"));
  assert.ok(prompt.includes("## Next Steps"));
  assert.ok(prompt.includes("## Critical Context"));
  assert.equal(prompt.includes("Additional focus:"), false);
  assert.equal(prompt.endsWith(INITIAL_SUMMARY_INSTRUCTIONS), true);
});

test("update prompt includes previous summary, additive rule, and same three sections", () => {
  const prompt = buildSummaryPrompt({
    history: prefixMessages(),
    previousSummary: "Existing summary marker",
    customInstructions: "focus on corrections",
  });

  const conversationIndex = prompt.indexOf("<conversation>");
  const previousIndex = prompt.indexOf(
    "<previous-summary>\nExisting summary marker\n</previous-summary>",
  );
  const instructionIndex = prompt.indexOf(UPDATE_SUMMARY_INSTRUCTIONS);
  const focusIndex = prompt.indexOf(
    "\n\nAdditional focus: focus on corrections",
  );

  assert.ok(conversationIndex >= 0);
  assert.ok(previousIndex > conversationIndex);
  assert.ok(instructionIndex > previousIndex);
  assert.equal(focusIndex, prompt.length - "\n\nAdditional focus: focus on corrections".length);
  assert.ok(prompt.startsWith("<conversation>\n"));
  assert.ok(prompt.includes("[User]: Prefix user marker"));
  assert.equal(prompt.includes(INITIAL_SUMMARY_INSTRUCTIONS), false);
  assert.equal(prompt.includes("{PREFERENCES_AND_STEERING_SECTIONS}"), false);
  assert.equal(prompt.includes("Constraints & Preferences"), false);
  assert.ok(prompt.includes("The messages above are NEW conversation messages"));
  assert.ok(
    prompt.includes(
      "- Preserve still-relevant constraints, preferences, and reactive user feedback. Add new feedback that qualifies, replace superseded guidance, and do not broaden a one-off correction into a standing preference.",
    ),
  );
  assert.ok(prompt.includes(CONSTRAINTS_SECTION));
  assert.ok(prompt.includes(PREFERENCES_SECTION));
  assert.ok(prompt.includes(STEERING_SECTION));
  assert.equal(prompt.includes(UPDATE_SUMMARY_INSTRUCTIONS), true);
});

test("initial and update instructions share the exact new sections once each", () => {
  for (const instructions of [
    INITIAL_SUMMARY_INSTRUCTIONS,
    UPDATE_SUMMARY_INSTRUCTIONS,
  ]) {
    assert.equal(instructions.split("## Constraints\n").length - 1, 1);
    assert.equal(instructions.split("## Preferences\n").length - 1, 1);
    assert.equal(
      instructions.split("## User Steering & Corrections\n").length - 1,
      1,
    );
    assert.ok(instructions.includes(CONSTRAINTS_SECTION));
    assert.ok(instructions.includes(PREFERENCES_SECTION));
    assert.ok(instructions.includes(STEERING_SECTION));
    assert.ok(
      instructions.includes(
        "Keep each section concise. Preserve exact file paths, function names, and error messages.",
      ),
    );
  }
});

test("split-turn prefix prompt keeps Pi's three-section instructions and optional focus", () => {
  const prompt = buildTurnPrefixPrompt({
    turnPrefix: prefixMessages(),
    customInstructions: "focus on the original request",
  });

  assert.ok(prompt.startsWith("# Conversation\n"));
  assert.ok(prompt.includes("[User]: Prefix user marker"));
  assert.ok(prompt.includes("\n\n# Instructions\n"));
  assert.ok(prompt.includes(TURN_PREFIX_SUMMARY_INSTRUCTIONS));
  assert.ok(prompt.includes("## Original Request"));
  assert.ok(prompt.includes("## Progress So Far"));
  assert.ok(prompt.includes("## Context Needed to Continue"));
  assert.ok(
    prompt.includes(
      "Only summarize information explicitly present above. Do not infer or recreate later messages.",
    ),
  );
  assert.equal(prompt.includes("<conversation>"), false);
  assert.equal(prompt.includes("## User Steering & Corrections"), false);
  assert.equal(prompt.endsWith("\n\nAdditional focus: focus on the original request"), true);
});

test("standalone summary context is just the fixed system prompt and one user text message", () => {
  const context = createSummaryContext("Prompt body marker");

  assert.equal(context.systemPrompt, SUMMARY_SYSTEM_PROMPT);
  assert.equal(context.messages.length, 1);
  const message = context.messages[0];
  assert.equal(message.role, "user");
  assert.equal(typeof message.timestamp, "number");
  assert.deepEqual(message.content, [
    { type: "text", text: "Prompt body marker" },
  ]);
  assert.equal(Object.hasOwn(context, "tools"), false);
});
