# pi-customized-compaction

A Pi extension (target: **Pi 1.12.0**) that replaces Pi's fixed per-model compaction budgets with **context-window bands**. Each band sets how much context models can use before compaction and how much recent history to keep, without maintaining a per-model list.

It also produces a handoff summary that explicitly preserves what you corrected during the conversation — reactive steering, not just objective facts — and can optionally route summarization to a dedicated, cheaper model, warning you before it falls back to the current model.

The extension owns the policy decisions (when to compact, what to keep, which model summarizes). Pi remains the session engine: it stores the compaction entries, captures the system checkpoint, and rebuilds context for the next request. It adds no UI or commands; `/compact` remains Pi's.

## Requirements

- Pi **1.12.0** (`@earendil-works/pi-coding-agent` / `@earendil-works/pi-ai` 1.12.0)
- Node 24 for development/tests

## Installation

```bash
pi install git:github.com/baronem/pi-customized-compaction
```

`pi` installs into its configured agent directory (`<agent-dir>`, normally `~/.pi/agent`; set with `--agent-dir` or `PI_CODING_AGENT_DIR`). Setup uses two separate files:

| Purpose | Location |
| --- | --- |
| Extension policy | `<agent-dir>/pi-customized-compaction/settings.json` — copy the generated `settings.example.json` there and edit |
| Pi host compaction settings | `<agent-dir>/settings.json` or a trusted project's `.pi/settings.json` |

On session start, the extension creates `<agent-dir>/pi-customized-compaction/settings.example.json` if absent. Configure both files as described below and reload Pi (`/reload` or restart).

## Configuration

### 1. Extension policy: `pi-customized-compaction/settings.json`

At session start (including `/reload`), the extension creates the settings directory if needed and writes `<agent-dir>/pi-customized-compaction/settings.example.json` with this example if the file is absent. It never overwrites an existing example and never creates or overwrites `settings.json`. Only `settings.json` is read as policy; there is one active policy file, loaded at session start, with no file watcher or environment overrides. Copy the example there, edit it, and reload:

```json
{
  "contextWindowBands": [
    {
      "upToContextTokens": 200000,
      "compactAt": { "fractionOfWindow": 0.80, "maxUsedTokens": 150000 },
      "keepRecentTokens": 25000
    },
    {
      "upToContextTokens": "infinite",
      "compactAt": { "fractionOfWindow": 0.80, "maxUsedTokens": 400000 },
      "keepRecentTokens": 50000
    }
  ],
  "summary": { "model": "current" }
}
```

The generated example is not active until you copy it to `settings.json`. There is exactly one active policy file, and it is validated strictly:

- Both top-level fields are required; unknown keys are rejected.
- `contextWindowBands` must be non-empty. Numeric `upToContextTokens` ceilings are inclusive positive safe integers and must strictly increase (they are not sorted for you). The last band must use `"infinite"` and may be the sole band; no earlier band may use it.
- `maxUsedTokens` and `keepRecentTokens` are non-negative safe integers; `fractionOfWindow` is a number in `[0, 1]`.
- There are **no defaults**. A missing or invalid `settings.json` is an error: the extension reports the file and field, points to `settings.example.json` when missing, and makes no summary requests. Example-write failures are reported separately and do not block a readable valid `settings.json`. Invalid policy cancels the manual `/compact` hook (so Pi's native summarizer does not run in its place). It does not change Pi's automatic-compaction setting: native automatic compaction remains governed by the host `compaction.enabled` value described below.

Band selection uses the current model's advertised context window `W`: the active band is the first one whose `upToContextTokens` is `"infinite"` or at least `W`. A model whose window exactly equals a numeric ceiling belongs to that band. From there:

```text
compactAtUsedTokens   = min(W * fractionOfWindow, maxUsedTokens)
compactionThreshold   = min(compactAtUsedTokens, 0.90 * W)
effectiveKeep         = min(keepRecentTokens, floor(0.50 * W))
```

Both `compactAt` values describe used context, and whichever comes first wins. The automatic check uses this threshold, which is never above 90% of the advertised window. There is no 10% minimum: the threshold is never raised above `maxUsedTokens`. Retention is unchanged and never exceeds half the window (e.g. a 20k-token model keeps at most 10k recent tokens, whatever the band says). A threshold crossing is an opportunity to compact, not an instruction to shrink: if nothing falls outside the keep budget, compaction is a no-op.

### Which model writes the summary?

`summary.model` is either:

```json
{ "summary": { "model": "current" } }
```

(the session's current model and thinking level — no fallback notice), or a dedicated model:

```json
{ "summary": { "model": "provider/model-id", "thinkingLevel": "low" } }
```

- Split on the **first** slash, so model IDs may contain slashes.
- The model must resolve through Pi's registry and `thinkingLevel` must be supported by that model; otherwise the config is invalid (reported at startup, not silently fallen back).
- `thinkingLevel` is required with a dedicated model and rejected with `"current"`.

Before calling a dedicated model, the extension estimates the required summary window (padded trigger span). If the dedicated model's window is too small, it skips the call and **notifies you first** — naming both models and the reason — because the fallback request can cost money. The same notice appears if the dedicated call fails. Once fallen back, the rest of that compaction uses the current model; if that fails too, nothing is committed.

Failed summary attempts are also appended as JSON lines to `errors.jsonl` beside `settings.json`. Each line records the time, model, thinking level and sanitized cause, plus status, provider code or request ID when safely available. It does not record prompts or raw provider errors, and a log-write failure does not affect compaction.

### 2. Pi host settings: `settings.json`

In Pi's **own** global or trusted project `settings.json`, set:

```json
{
  "compaction": { "enabled": false, "keepRecentTokens": 0 }
}
```

- `enabled: false` turns off Pi's native automatic threshold checks and native overflow compaction (the manual `/compact` command still runs). The extension cannot set this for you. If it is not `false`, the extension warns at startup that native auto-compaction is still active and pauses its own automatic/overflow paths so the two never compete; manual compaction still works when admitted.
- `keepRecentTokens: 0` is an *admission* setting only: it lets manual `/compact` (and `ctx.compact()`) hand the cut to the extension instead of exiting early. Your real retention policy comes from the bands above. If the effective value for the selected model (per-model override first, then the ordinary setting) is not `0`, the extension warns that `/compact` might exit before handing over the cut — but if the hook still fires, it compacts with your policy. A value of `0` does not bypass unrelated native exits (no model selected, invalid native settings, already-compacted tail, or genuinely nothing to summarize).

Setup warnings are deduplicated per session and rechecked when the model changes. The extension never edits your settings files.

## Behavior

- **Manual** (`/compact [instructions]`): handled by the extension with no threshold check; optional instructions are appended as an additional focus for the summary. An invalid policy or an unsafe/no-op cut cancels the hook rather than falling through to Pi's summarizer.
- **Automatic**: at a completed turn boundary, the extension checks the threshold and appends a compaction draft to that boundary, which Pi commits; the stored summary plus the retained tail are what Pi sends next. Before an idle prompt, it checks existing history and triggers Pi's ordinary `ctx.compact()` path only when the threshold is crossed and a cut is viable, while still allowing the input through unchanged.
- **Overflow recovery**: if a request fails with a context-overflow error, the extension can omit the failed attempt from model context, compact once, and continue once with the repaired context. It never loops: a second overflow makes no edits and no retry, and its provider error is surfaced. The failed attempts stay in the raw transcript — only the retry's context omits the first one.
- **Summaries** use Pi 1.12.0's structured checkpoint format, with `Preferences` and `User Steering & Corrections` sections split out so corrections you gave in response to actual assistant output are preserved with their scope, without broadening one-off fixes into standing preferences. Split turns (a single turn larger than the keep budget) use a history call followed by a prefix call and merge them; when there is no older history to summarize, they make just one prefix call (using the previous summary or `No prior history.` as the history portion).

## Development

For local development, `-ne` disables Pi's discovered, configured, and built-in extensions while `-e` explicitly loads this checkout; the relative imports in `index.ts` resolve within the checkout:

```bash
pi -ne -e ./index.ts
```

```bash
npm install
npm run typecheck   # tsc --noEmit
npm test            # Node's built-in test runner, offline
```

The test suite uses scripted fake providers and requires no credentials or real model calls.

Layout:

| File | Responsibility |
| --- | --- |
| `index.ts` | Pi event registration, session state, diagnostics, commit adapters |
| `src/config.ts` | Policy JSON reading/validation, native setup checks |
| `src/error-log.ts` | Best-effort JSONL logging for failed summary attempts |
| `src/policy.ts` | Band selection and budget formulas |
| `src/prepare.ts` | Context accounting, projected cut selection, file lists |
| `src/prompts.ts` | Summarizer system prompt and request builders |
| `src/summarize.ts` | Summary request execution, fallback, usage/file-tag assembly |
| `test/` | Unit tests plus in-process SDK integration fixtures |

## Attribution

The summary prompt wording and baseline cut/accounting behavior are adapted from Pi 1.12.0 (MIT). See `NOTICE` for the upstream copyright and permission notice. The extension uses only documented Pi extension hooks and public package exports.
