/**
 * In-process SDK integration tests against real Pi 1.12.0 wiring.
 *
 * Everything runs offline: a scripted fake provider is the only registered
 * provider, the session/settings managers are in-memory, cwd/agentDir are
 * fresh temp directories, and the extension policy comes from a temp config
 * file injected through `createCustomizedCompaction({ configPath })`.
 * The fake provider throws on any unplanned request.
 */

import assert from "node:assert/strict";
import { mkdir, mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";

import {
	createAssistantMessageEventStream,
	getCurrentSystemPrompt,
	type AssistantMessage,
	type Message,
	type Model,
	type Usage,
} from "@earendil-works/pi-ai";
import {
	createAgentSession,
	DefaultResourceLoader,
	SessionManager,
	SettingsManager,
	type AgentSession,
	type ExtensionFactory,
	type ProviderConfig,
	type SessionEntry,
} from "@earendil-works/pi-coding-agent";

import { createCustomizedCompaction } from "../index.ts";

/** Verbatim standalone summarizer system prompt (Pi 1.12.0 compaction prompt). */
const SUMMARY_SYSTEM_PROMPT = `You are a context summarization assistant. Your task is to read a conversation between a user and an AI assistant, then produce a structured summary following the exact format specified.

Do NOT continue the conversation. Do NOT respond to any questions in the conversation. ONLY output the structured summary.`;

const PROVIDER = "compaction-test";
const MODEL_ID = "chat";
const OVERFLOW_ERROR =
	"400 context_length_exceeded: Your input exceeds the context window of this model (prompt is too long)";

const FIXTURE_MODEL: Model<"openai-completions"> = {
	id: MODEL_ID,
	name: "compaction-test chat",
	api: "openai-completions",
	provider: PROVIDER,
	baseUrl: "http://127.0.0.1:1",
	reasoning: false,
	input: ["text"],
	cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
	contextWindow: 1000,
	maxTokens: 64,
};

type Category = "conversation" | "summary";

type ScriptedResult =
	| { kind: "text"; text: string; usage?: Usage }
	| { kind: "overflow" }
	| { kind: "error"; errorMessage: string };

interface ScriptEntry {
	expect: Category;
	result: ScriptedResult;
}

interface RecordedCall {
	category: Category;
	modelRef: string;
	texts: string[];
	userTexts: string[];
}

interface Recorder {
	script: ScriptEntry[];
	calls: RecordedCall[];
}

function makeUsage(input: number, output: number): Usage {
	return {
		input,
		output,
		cacheRead: 0,
		cacheWrite: 0,
		totalTokens: input + output,
		cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
	};
}

/** Plain text of approximately `tokens` estimated tokens (4 chars/token). */
function pad(label: string, tokens: number): string {
	const total = tokens * 4;
	const head = `${label} `;
	return (head + "x".repeat(Math.max(0, total - head.length))).slice(0, total);
}

function messageText(message: Message): string {
	if (typeof message.content === "string") return message.content;
	return message.content
		.map((block) => (block.type === "text" ? block.text : ""))
		.join("\n");
}

function entryText(entry: SessionEntry): string {
	if (entry.type !== "message") return "";
	const message = entry.message as { content?: unknown; summary?: unknown };
	if (typeof message.content === "string") return message.content;
	if (Array.isArray(message.content)) {
		return message.content
			.map((block) =>
				(block as { type?: string }).type === "text"
					? ((block as { text?: string }).text ?? "")
					: "",
			)
			.join("\n");
	}
	return typeof message.summary === "string" ? message.summary : "";
}

function assistantMessage(partial: Partial<AssistantMessage>): AssistantMessage {
	return {
		role: "assistant",
		content: [],
		api: "openai-completions",
		provider: PROVIDER,
		model: MODEL_ID,
		usage: makeUsage(0, 0),
		stopReason: "stop",
		timestamp: Date.now(),
		...partial,
	};
}

function runScripted(recorder: Recorder, model: Model<any>, context: { messages: Message[] }) {
	const systemPrompt = getCurrentSystemPrompt(context.messages);
	const category: Category = systemPrompt === SUMMARY_SYSTEM_PROMPT ? "summary" : "conversation";
	const modelRef = `${model.provider}/${model.id}`;

	// Record before validating the script: Pi may turn a provider exception into
	// an ordinary error message, but an unexpected request must remain visible
	// to the test's final assertions.
	recorder.calls.push({
		category,
		modelRef,
		texts: context.messages.map(messageText),
		userTexts: context.messages
			.filter((message) => message.role === "user")
			.map(messageText),
	});

	const entry = recorder.script[0];
	if (!entry) {
		throw new Error(`compaction-test: unexpected ${category} request (script exhausted)`);
	}
	if (entry.expect !== category) {
		throw new Error(
			`compaction-test: expected a ${entry.expect} request, got ${category} request`,
		);
	}
	if (modelRef !== `${PROVIDER}/${MODEL_ID}`) {
		throw new Error(`compaction-test: unexpected model ${modelRef}`);
	}
	recorder.script.shift();

	const stream = createAssistantMessageEventStream();
	const result = entry.result;

	if (result.kind === "overflow" || result.kind === "error") {
		const errorMessage = result.kind === "overflow" ? OVERFLOW_ERROR : result.errorMessage;
		const message = assistantMessage({
			content: [],
			usage: makeUsage(0, 0),
			stopReason: "error",
			errorMessage,
		});
		stream.push({ type: "error", reason: "error", error: message });
		stream.end(message);
		return stream;
	}

	const partial = assistantMessage({ content: [] });
	stream.push({ type: "start", partial });
	partial.content = [{ type: "text", text: "" }];
	stream.push({ type: "text_start", contentIndex: 0, partial });
	partial.content = [{ type: "text", text: result.text }];
	stream.push({ type: "text_delta", contentIndex: 0, delta: result.text, partial });

	const finalMessage = assistantMessage({
		content: [{ type: "text", text: result.text }],
		usage: result.usage ?? makeUsage(10, 5),
		stopReason: "stop",
	});
	stream.push({ type: "text_end", contentIndex: 0, content: result.text, partial: finalMessage });
	stream.push({ type: "done", reason: "stop", message: finalMessage });
	stream.end(finalMessage);
	return stream;
}

function assertScriptComplete(recorder: Recorder, expected: readonly Category[]): void {
	assert.deepEqual(
		recorder.calls.map((call) => call.category),
		[...expected],
		"compaction-test recorded unexpected requests",
	);
	assert.deepEqual(
		recorder.calls.map((call) => call.modelRef),
		expected.map(() => `${PROVIDER}/${MODEL_ID}`),
		"compaction-test recorded an unexpected model request",
	);
	assert.equal(
		recorder.script.length,
		0,
		"compaction-test script was not fully consumed",
	);
}

test("scripted provider records unexpected calls even if the exception is swallowed", () => {
	const context = { messages: [] as Message[] };

	const extraRecorder: Recorder = {
		script: [{ expect: "conversation", result: { kind: "text", text: "FIRST_REPLY" } }],
		calls: [],
	};
	runScripted(extraRecorder, FIXTURE_MODEL, context);
	assert.throws(
		() => runScripted(extraRecorder, FIXTURE_MODEL, context),
		/script exhausted/,
	);
	assert.equal(extraRecorder.calls.length, 2);
	assert.throws(
		() => assertScriptComplete(extraRecorder, ["conversation"]),
		/recorded unexpected requests/,
	);

	const categoryRecorder: Recorder = {
		script: [{ expect: "summary", result: { kind: "text", text: "UNUSED" } }],
		calls: [],
	};
	assert.throws(
		() => runScripted(categoryRecorder, FIXTURE_MODEL, context),
		/expected a summary request, got conversation request/,
	);
	assert.equal(categoryRecorder.calls.length, 1);
	assert.equal(categoryRecorder.script.length, 1);
	assert.throws(
		() => assertScriptComplete(categoryRecorder, []),
		/recorded unexpected requests/,
	);

	const modelRecorder: Recorder = {
		script: [{ expect: "conversation", result: { kind: "text", text: "UNUSED" } }],
		calls: [],
	};
	const wrongModel = { ...FIXTURE_MODEL, id: "other" };
	assert.throws(
		() => runScripted(modelRecorder, wrongModel, context),
		/unexpected model compaction-test\/other/,
	);
	assert.equal(modelRecorder.calls.length, 1);
	assert.equal(modelRecorder.calls[0].modelRef, `${PROVIDER}/other`);
	assert.equal(modelRecorder.script.length, 1);
	assert.throws(
		() => assertScriptComplete(modelRecorder, ["conversation"]),
		/recorded an unexpected model request/,
	);
});

function createProviderFactory(recorder: Recorder): ExtensionFactory {
	return (pi) => {
		const config: ProviderConfig = {
			baseUrl: "http://127.0.0.1:1",
			apiKey: "fixture-only",
			api: "openai-completions",
			models: [
				{
					id: MODEL_ID,
					name: "compaction-test chat",
					reasoning: false,
					input: ["text"],
					cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
					contextWindow: 1000,
					maxTokens: 64,
				},
			],
			streamSimple: (model, context) => runScripted(recorder, model, context),
		};
		pi.registerProvider(PROVIDER, config);
	};
}

interface Harness {
	session: AgentSession;
	sessionManager: SessionManager;
	recorder: Recorder;
	dispose: () => Promise<void>;
}

async function createHarness(options: {
	script: ScriptEntry[];
	seed: (sessionManager: SessionManager) => void;
}): Promise<Harness> {
	const root = await mkdtemp(join(tmpdir(), "pi-customized-compaction-sdk-"));
	let session: AgentSession | undefined;
	const dispose = async () => {
		session?.dispose();
		session = undefined;
		await rm(root, { recursive: true, force: true });
	};

	try {
		const cwd = join(root, "cwd");
		const agentDir = join(root, "agent");
		await mkdir(cwd, { recursive: true });
		await mkdir(agentDir, { recursive: true });

		// 1,000-token window: compact at 80% full or 800 used tokens -> trigger at 800; keep 100.
		const configPath = join(agentDir, "customized-compaction.json");
		await writeFile(
			configPath,
			JSON.stringify({
				contextWindowBands: [
					{
						upToContextTokens: "infinite",
						compactAt: { fractionOfWindow: 0.8, maxUsedTokens: 800 },
						keepRecentTokens: 100,
					},
				],
				summary: { model: "current" },
			}),
		);

		const settingsManager = SettingsManager.inMemory({
			compaction: { enabled: false, keepRecentTokens: 0 },
			retry: { enabled: false },
		});
		const sessionManager = SessionManager.inMemory(cwd);
		options.seed(sessionManager);

		const recorder: Recorder = { script: [...options.script], calls: [] };
		const resourceLoader = new DefaultResourceLoader({
			cwd,
			agentDir,
			settingsManager,
			extensionFactories: [
				createProviderFactory(recorder),
				createCustomizedCompaction({ configPath }),
			],
			// Keep the system checkpoint tiny so it does not dominate the
			// backward keep-budget walk in the overflow fixture.
			systemPrompt: "You are a minimal fixture assistant.",
			noSkills: true,
			noPromptTemplates: true,
			noThemes: true,
			noContextFiles: true,
		});
		await resourceLoader.reload();

		const created = await createAgentSession({
			cwd,
			agentDir,
			model: FIXTURE_MODEL,
			thinkingLevel: "off",
			resourceLoader,
			sessionManager,
			settingsManager,
			noTools: "all",
		});
		session = created.session;
		await session.bindExtensions({ mode: "print" });
		await session.setModel(FIXTURE_MODEL);

		return {
			session,
			sessionManager,
			recorder,
			dispose,
		};
	} catch (error) {
		await dispose();
		throw error;
	}
}

function seedUser(sessionManager: SessionManager, text: string): string {
	return sessionManager.appendMessage({ role: "user", content: text, timestamp: Date.now() });
}

function seedAssistant(
	sessionManager: SessionManager,
	text: string,
	usage: Usage = makeUsage(50, 10),
): string {
	return sessionManager.appendMessage(
		assistantMessage({ content: [{ type: "text", text }], usage }),
	);
}

function compactions(sessionManager: SessionManager): SessionEntry[] {
	return sessionManager.getBranch().filter((entry) => entry.type === "compaction");
}

function entryIdByTextPrefix(sessionManager: SessionManager, prefix: string): string {
	const entry = sessionManager
		.getBranch()
		.find((candidate) => entryText(candidate).startsWith(prefix));
	assert.ok(entry, `expected a branch entry starting with ${prefix}`);
	return entry.id;
}

test("manual compaction replaces the native cut with our summary and kept tail", { timeout: 3000 }, async () => {
	const ids = new Map<string, string>();
	const harness = await createHarness({
		script: [
			{
				expect: "summary",
				result: { kind: "text", text: "MANUAL_SUMMARY_SENTINEL", usage: makeUsage(20, 5) },
			},
		],
		seed: (sessionManager) => {
			ids.set("U1", seedUser(sessionManager, pad("USER_ONE", 60)));
			ids.set("A1", seedAssistant(sessionManager, pad("ASSISTANT_ONE", 60)));
			ids.set("U2", seedUser(sessionManager, pad("USER_TWO", 60)));
			ids.set("A2", seedAssistant(sessionManager, pad("ASSISTANT_TWO", 60)));
		},
	});

	try {
		const result = await harness.session.compact();

		assert.equal(result.summary, "MANUAL_SUMMARY_SENTINEL");
		// Native keep=0 proposes the latest assistant; our keep=100 keeps U2+A2.
		assert.equal(result.firstKeptEntryId, ids.get("U2"));
		assert.ok(result.tokensBefore > 0);

		assertScriptComplete(harness.recorder, ["summary"]);

		const saved = compactions(harness.sessionManager);
		assert.equal(saved.length, 1);
		const entry = saved[0];
		assert.equal(entry.type, "compaction");
		if (entry.type === "compaction") {
			assert.equal(entry.summary, "MANUAL_SUMMARY_SENTINEL");
			assert.equal(entry.firstKeptEntryId, ids.get("U2"));
		}

		// Raw history is still stored, not rewritten.
		const branchIds = new Set(harness.sessionManager.getBranch().map((e) => e.id));
		assert.ok(branchIds.has(ids.get("U1")!));
		assert.ok(branchIds.has(ids.get("A1")!));
	} finally {
		await harness.dispose();
	}
});

test("automatic compaction commits at the turn boundary and replays on the next prompt", { timeout: 3000 }, async () => {
	const harness = await createHarness({
		script: [
			{
				expect: "conversation",
				// Reports 900 tokens against an 800 threshold.
				result: { kind: "text", text: pad("RECENT_REPLY", 60), usage: makeUsage(840, 60) },
			},
			{
				expect: "summary",
				result: { kind: "text", text: "AUTO_SUMMARY_SENTINEL", usage: makeUsage(30, 5) },
			},
			{
				expect: "conversation",
				result: { kind: "text", text: "SECOND_REPLY", usage: makeUsage(50, 5) },
			},
		],
		seed: (sessionManager) => {
			seedUser(sessionManager, pad("OLDER_USER", 60));
			seedAssistant(sessionManager, pad("OLDER_REPLY", 60));
		},
	});

	try {
		await harness.session.prompt(pad("RECENT_PROMPT", 60));

		// Compaction happened at the boundary; it did not cause an extra request.
		assert.deepEqual(
			harness.recorder.calls.map((call) => call.category),
			["conversation", "summary"],
		);

		const saved = compactions(harness.sessionManager);
		assert.equal(saved.length, 1);
		const entry = saved[0];
		assert.equal(entry.type, "compaction");
		if (entry.type === "compaction") {
			assert.equal(entry.summary, "AUTO_SUMMARY_SENTINEL");
			assert.equal(
				entry.firstKeptEntryId,
				entryIdByTextPrefix(harness.sessionManager, "RECENT_PROMPT"),
			);
		}

		await harness.session.prompt("SECOND_PROMPT_TEXT");

		assertScriptComplete(harness.recorder, ["conversation", "summary", "conversation"]);
		assert.equal(compactions(harness.sessionManager).length, 1);

		const replay = harness.recorder.calls[2].texts.join("\n");
		assert.ok(replay.includes("AUTO_SUMMARY_SENTINEL"));
		assert.ok(replay.includes("RECENT_PROMPT"));
		assert.ok(replay.includes("RECENT_REPLY"));
		assert.ok(!replay.includes("OLDER_USER"));
		assert.ok(!replay.includes("OLDER_REPLY"));
	} finally {
		await harness.dispose();
	}
});

test("idle pre-prompt compaction summarizes existing history before allowing a new prompt", { timeout: 3000 }, async () => {
	const olderUser = pad("IDLE_OLDER_USER", 60);
	const olderAssistant = pad("IDLE_OLDER_ASSISTANT", 60);
	const retainedUser = pad("IDLE_RETAINED_USER", 60);
	const retainedAssistant = pad("IDLE_RETAINED_ASSISTANT", 60);
	const incomingPrompt = pad("IDLE_INCOMING_PROMPT", 20);
	const retainedUserId = { current: "" };
	const harness = await createHarness({
		script: [
			{
				expect: "summary",
				result: { kind: "text", text: "IDLE_SUMMARY_SENTINEL", usage: makeUsage(30, 5) },
			},
			{
				expect: "conversation",
				result: { kind: "text", text: "IDLE_REPLY", usage: makeUsage(50, 5) },
			},
		],
		seed: (sessionManager) => {
			seedUser(sessionManager, olderUser);
			seedAssistant(sessionManager, olderAssistant);
			retainedUserId.current = seedUser(sessionManager, retainedUser);
			// Existing history is above the 800-token threshold before any prompt.
			seedAssistant(sessionManager, retainedAssistant, makeUsage(840, 60));
		},
	});

	try {
		await harness.session.prompt(incomingPrompt);

		// The summary request precedes the conversation request, and the new
		// prompt was not yet part of the summarized history.
		assertScriptComplete(harness.recorder, ["summary", "conversation"]);
		const summaryText = harness.recorder.calls[0].texts.join("\n");
		assert.ok(!summaryText.includes(incomingPrompt));

		const conversation = harness.recorder.calls[1];
		const conversationText = conversation.texts.join("\n");
		assert.ok(conversationText.includes("IDLE_SUMMARY_SENTINEL"));
		assert.ok(conversationText.includes(retainedUser));
		assert.ok(conversationText.includes(retainedAssistant));
		assert.equal(
			conversation.userTexts.filter((text) => text === incomingPrompt).length,
			1,
		);
		assert.equal(conversationText.split(incomingPrompt).length - 1, 1);
		assert.ok(!conversationText.includes(olderUser));
		assert.ok(!conversationText.includes(olderAssistant));

		const saved = compactions(harness.sessionManager);
		assert.equal(saved.length, 1);
		const entry = saved[0];
		assert.equal(entry.type, "compaction");
		if (entry.type === "compaction") {
			assert.equal(entry.summary, "IDLE_SUMMARY_SENTINEL");
			assert.equal(entry.firstKeptEntryId, retainedUserId.current);
		}
	} finally {
		await harness.dispose();
	}
});

test("overflow recovery omits once, compacts once, and stops after a second overflow", { timeout: 3000 }, async () => {
	const harness = await createHarness({
		script: [
			{ expect: "conversation", result: { kind: "overflow" } },
			{
				expect: "summary",
				result: { kind: "text", text: "OVERFLOW_SUMMARY_SENTINEL", usage: makeUsage(30, 5) },
			},
			{ expect: "conversation", result: { kind: "overflow" } },
		],
		seed: (sessionManager) => {
			seedUser(sessionManager, pad("OLDER_USER", 60));
			seedAssistant(sessionManager, pad("OLDER_REPLY", 60));
			seedUser(sessionManager, pad("RECENT_USER", 60));
			seedAssistant(sessionManager, pad("RECENT_REPLY", 20));
		},
	});

	try {
		await harness.session.prompt(pad("INCOMING_PROMPT", 20));

		assertScriptComplete(harness.recorder, ["conversation", "summary", "conversation"]);

		const retry = harness.recorder.calls[2];
		const retryText = retry.texts.join("\n");
		assert.ok(retryText.includes("OVERFLOW_SUMMARY_SENTINEL"));
		assert.ok(retryText.includes("RECENT_USER"));
		assert.ok(retryText.includes("INCOMING_PROMPT"));
		assert.ok(!retryText.includes("context_length_exceeded"));

		// No synthetic user message was fabricated for the retry: the only
		// human user messages are the retained recent prompt and the
		// incoming prompt (the compaction summary is also carried as a
		// user-role LLM message, ahead of them).
		const humanTexts = retry.userTexts.filter(
			(text) => text.startsWith("RECENT_USER") || text.startsWith("INCOMING_PROMPT"),
		);
		assert.equal(humanTexts.length, 2);
		assert.equal(retry.userTexts.length, 3);
		assert.ok(retry.userTexts[0].includes("OVERFLOW_SUMMARY_SENTINEL"));

		const branch = harness.sessionManager.getBranch();

		// Both failed attempts remain in raw history; the second one is not
		// omitted or recovered again.
		const failed = branch.filter(
			(entry): entry is Extract<SessionEntry, { type: "message" }> =>
				entry.type === "message" &&
				entry.message.role === "assistant" &&
				entry.message.stopReason === "error" &&
				typeof entry.message.errorMessage === "string" &&
				entry.message.errorMessage.includes("context_length_exceeded"),
		);
		assert.equal(failed.length, 2, "expected both failed attempts in raw history");
		const firstFailure = failed[0];
		const secondFailure = failed[1];

		// Only the first failed attempt is omitted from model context.
		const omissions = branch.filter((entry) => entry.type === "context_edit");
		assert.equal(omissions.length, 1);
		const omission = omissions[0];
		assert.equal(omission?.type, "context_edit");
		if (omission?.type === "context_edit") {
			assert.equal(omission.targetId, firstFailure.id);
			assert.equal(omission.replacement, null);
		}
		assert.notEqual(omission?.targetId, secondFailure.id);

		// Exactly one compaction; no second recovery was proposed.
		const saved = compactions(harness.sessionManager);
		assert.equal(saved.length, 1);
		const entry = saved[0];
		assert.equal(entry.type, "compaction");
		if (entry.type === "compaction") {
			assert.equal(entry.summary, "OVERFLOW_SUMMARY_SENTINEL");
		}

		// The second provider error is surfaced to the SDK caller without
		// throwing away the session transcript.
		const finalMessage = harness.session.messages.at(-1);
		assert.equal(finalMessage?.role, "assistant");
		if (finalMessage?.role === "assistant") {
			assert.equal(finalMessage.stopReason, "error");
			assert.ok(finalMessage.errorMessage?.includes("context_length_exceeded"));
		}
	} finally {
		await harness.dispose();
	}
});
