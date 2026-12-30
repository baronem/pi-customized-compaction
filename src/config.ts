import { mkdir, readFile, writeFile } from "node:fs/promises";
import { dirname, join } from "node:path";
import { getSupportedThinkingLevels } from "@earendil-works/pi-ai/compat";
import type { Api, Model, ModelThinkingLevel } from "@earendil-works/pi-ai";
import type { ExtensionAPI, ModelRegistry } from "@earendil-works/pi-coding-agent";

export interface ReserveConfig {
  fraction: number;
  capTokens: number;
}

export interface ContextWindowBand {
  fromContextTokens: number;
  reserve: ReserveConfig;
  keepRecentTokens: number;
}

export type SummaryConfig =
  | { model: "current" }
  | { model: Model<Api>; thinkingLevel: ModelThinkingLevel };

export interface Config {
  contextWindowBands: ContextWindowBand[];
  summary: SummaryConfig;
}

export type HostSettings = ReturnType<ExtensionAPI["getSettings"]>;

type UnknownRecord = Record<string, unknown>;

const TOP_LEVEL_KEYS = ["contextWindowBands", "summary"] as const;
const BAND_KEYS = ["fromContextTokens", "reserve", "keepRecentTokens"] as const;
const RESERVE_KEYS = ["fraction", "capTokens"] as const;
const SUMMARY_KEYS = ["model", "thinkingLevel"] as const;

export const EXAMPLE_SETTINGS_FILENAME = "settings.example.json";

/** First-run template written next to the active settings file; never read as policy. */
export const EXAMPLE_SETTINGS = {
  contextWindowBands: [
    {
      fromContextTokens: 0,
      reserve: { fraction: 0.33, capTokens: 50000 },
      keepRecentTokens: 25000,
    },
    {
      fromContextTokens: 200000,
      reserve: { fraction: 0.2, capTokens: 150000 },
      keepRecentTokens: 40000,
    },
    {
      fromContextTokens: 500000,
      reserve: { fraction: 0.5, capTokens: 600000 },
      keepRecentTokens: 50000,
    },
  ],
  summary: { model: "current" },
} as const;

export const EXAMPLE_SETTINGS_JSON = `${JSON.stringify(EXAMPLE_SETTINGS, null, 2)}\n`;

function isRecord(value: unknown): value is UnknownRecord {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function hasOwn(record: UnknownRecord, key: string): boolean {
  return Object.prototype.hasOwnProperty.call(record, key);
}

function invalid(path: string, detail: string): Error {
  return new Error(`Invalid customized compaction config "${path}": ${detail}`);
}

function checkKeys(
  record: UnknownRecord,
  allowed: readonly string[],
  fieldPath: string,
  path: string,
): void {
  for (const key of Object.keys(record)) {
    if (!allowed.includes(key)) {
      throw invalid(path, `${fieldPath}: unknown key "${key}"`);
    }
  }
}

function requireField(record: UnknownRecord, key: string, fieldPath: string, path: string): unknown {
  if (!hasOwn(record, key)) {
    throw invalid(path, `${fieldPath} is required`);
  }
  return record[key];
}

function nonNegativeSafeInteger(value: unknown, fieldPath: string, path: string): number {
  if (typeof value !== "number" || !Number.isSafeInteger(value) || value < 0) {
    throw invalid(path, `${fieldPath}: expected a non-negative safe integer, got ${String(value)}`);
  }
  return value;
}

function parseBand(value: unknown, index: number, path: string): ContextWindowBand {
  const bandPath = `contextWindowBands[${index}]`;
  if (!isRecord(value)) {
    throw invalid(path, `${bandPath}: expected an object`);
  }
  checkKeys(value, BAND_KEYS, bandPath, path);

  const fromContextTokens = nonNegativeSafeInteger(
    requireField(value, "fromContextTokens", `${bandPath}.fromContextTokens`, path),
    `${bandPath}.fromContextTokens`,
    path,
  );

  const reserveValue = requireField(value, "reserve", `${bandPath}.reserve`, path);
  if (!isRecord(reserveValue)) {
    throw invalid(path, `${bandPath}.reserve: expected an object`);
  }
  checkKeys(reserveValue, RESERVE_KEYS, `${bandPath}.reserve`, path);

  const fraction = requireField(
    reserveValue,
    "fraction",
    `${bandPath}.reserve.fraction`,
    path,
  );
  if (typeof fraction !== "number" || !Number.isFinite(fraction) || fraction < 0 || fraction > 1) {
    throw invalid(
      path,
      `${bandPath}.reserve.fraction: expected a finite number in [0, 1], got ${String(fraction)}`,
    );
  }

  const capTokens = nonNegativeSafeInteger(
    requireField(reserveValue, "capTokens", `${bandPath}.reserve.capTokens`, path),
    `${bandPath}.reserve.capTokens`,
    path,
  );

  const keepRecentTokens = nonNegativeSafeInteger(
    requireField(value, "keepRecentTokens", `${bandPath}.keepRecentTokens`, path),
    `${bandPath}.keepRecentTokens`,
    path,
  );

  return {
    fromContextTokens,
    reserve: { fraction, capTokens },
    keepRecentTokens,
  };
}

function parseSummary(value: unknown, registry: ModelRegistry, path: string): SummaryConfig {
  if (!isRecord(value)) {
    throw invalid(path, "summary: expected an object");
  }
  checkKeys(value, SUMMARY_KEYS, "summary", path);

  const modelValue = requireField(value, "model", "summary.model", path);
  if (typeof modelValue !== "string" || modelValue.length === 0) {
    throw invalid(path, "summary.model: expected a non-empty string");
  }

  if (modelValue === "current") {
    if (hasOwn(value, "thinkingLevel")) {
      throw invalid(path, 'summary.thinkingLevel is not allowed when summary.model is "current"');
    }
    return { model: "current" };
  }

  const slash = modelValue.indexOf("/");
  if (slash <= 0 || slash === modelValue.length - 1) {
    throw invalid(
      path,
      `summary.model: expected "current" or "provider/model-id", got ${JSON.stringify(modelValue)}`,
    );
  }
  const provider = modelValue.slice(0, slash);
  const modelId = modelValue.slice(slash + 1);

  const thinkingValue = requireField(value, "thinkingLevel", "summary.thinkingLevel", path);
  if (typeof thinkingValue !== "string" || thinkingValue.length === 0) {
    throw invalid(path, "summary.thinkingLevel: expected a non-empty string");
  }

  let model: Model<Api> | undefined;
  try {
    model = registry.find(provider, modelId);
  } catch (error) {
    const detail = error instanceof Error ? error.message : String(error);
    throw invalid(
      path,
      `summary.model: failed to resolve "${provider}/${modelId}": ${detail}`,
    );
  }
  if (!model) {
    throw invalid(path, `summary.model: unresolved model "${provider}/${modelId}"`);
  }
  if ((model as { type?: unknown }).type !== undefined && (model as { type?: unknown }).type !== "chat") {
    throw invalid(path, `summary.model: "${provider}/${modelId}" is not a chat model`);
  }

  const supported = getSupportedThinkingLevels(model);
  if (!supported.includes(thinkingValue as ModelThinkingLevel)) {
    throw invalid(
      path,
      `summary.thinkingLevel: unsupported level ${JSON.stringify(thinkingValue)} for "${provider}/${modelId}" (supported: ${supported.join(", ")})`,
    );
  }

  return {
    model,
    thinkingLevel: thinkingValue as ModelThinkingLevel,
  };
}

export function exampleSettingsPath(configPath: string): string {
  return join(dirname(configPath), EXAMPLE_SETTINGS_FILENAME);
}

export interface EnsureExampleSettingsResult {
  path: string;
  created: boolean;
  existing: boolean;
  error?: string;
}

/**
 * Ensure the settings directory exists and write the first-run example next
 * to the active settings file if it is absent. Existing examples are never
 * overwritten, and the active settings file is never created here.
 */
export async function ensureExampleSettings(configPath: string): Promise<EnsureExampleSettingsResult> {
  const directory = dirname(configPath);
  const path = exampleSettingsPath(configPath);
  try {
    await mkdir(directory, { recursive: true, mode: 0o700 });
  } catch (error) {
    const detail = error instanceof Error ? error.message : String(error);
    return { path, created: false, existing: false, error: detail };
  }

  try {
    await writeFile(path, EXAMPLE_SETTINGS_JSON, { encoding: "utf8", flag: "wx", mode: 0o600 });
    return { path, created: true, existing: false };
  } catch (error) {
    if (isRecord(error) && error.code === "EEXIST") {
      return { path, created: false, existing: true };
    }
    const detail = error instanceof Error ? error.message : String(error);
    return { path, created: false, existing: false, error: detail };
  }
}

/**
 * Validate already-parsed configuration against the public model registry.
 * No provider requests are made.
 */
export function parseConfig(raw: unknown, registry: ModelRegistry, path = "pi-customized-compaction/settings.json"): Config {
  if (!isRecord(raw)) {
    throw invalid(path, "root: expected a JSON object");
  }
  checkKeys(raw, TOP_LEVEL_KEYS, "root", path);

  const bandsValue = requireField(raw, "contextWindowBands", "contextWindowBands", path);
  if (!Array.isArray(bandsValue)) {
    throw invalid(path, "contextWindowBands: expected an array");
  }
  if (bandsValue.length === 0) {
    throw invalid(path, "contextWindowBands: expected at least one band");
  }

  const contextWindowBands = bandsValue.map((band, index) => parseBand(band, index, path));
  for (let index = 0; index < contextWindowBands.length; index++) {
    const band = contextWindowBands[index];
    if (index === 0 && band.fromContextTokens !== 0) {
      throw invalid(path, "contextWindowBands[0].fromContextTokens must be 0");
    }
    if (index > 0 && band.fromContextTokens <= contextWindowBands[index - 1].fromContextTokens) {
      throw invalid(
        path,
        `contextWindowBands[${index}].fromContextTokens must be strictly greater than the previous floor`,
      );
    }
  }

  const summaryValue = requireField(raw, "summary", "summary", path);
  const summary = parseSummary(summaryValue, registry, path);

  return { contextWindowBands, summary };
}

/**
 * Read and validate the single extension policy file. Missing files, malformed
 * JSON, unknown fields, and unresolved summary selections are errors; there
 * are no default policy values.
 */
export async function loadConfig(path: string, registry: ModelRegistry): Promise<Config> {
  let text: string;
  try {
    text = await readFile(path, "utf8");
  } catch (error) {
    if (isRecord(error) && error.code === "ENOENT") {
      const examplePath = exampleSettingsPath(path);
      throw new Error(
        `Unable to read customized compaction config "${path}": file not found. Copy "${examplePath}" to "${path}", edit it, then run /reload.`,
      );
    }
    const detail = error instanceof Error ? error.message : String(error);
    throw new Error(`Unable to read customized compaction config "${path}": ${detail}`);
  }

  let raw: unknown;
  try {
    raw = JSON.parse(text);
  } catch (error) {
    const detail = error instanceof Error ? error.message : String(error);
    throw invalid(path, `malformed JSON: ${detail}`);
  }

  return parseConfig(raw, registry, path);
}

/** True only when the user has explicitly disabled native automatic compaction. */
export function nativeAutoDisabled(settings: HostSettings): boolean {
  return settings.compaction?.enabled === false;
}

function modelKey(model: Model<Api>): string {
  return `${model.provider}/${model.id}`;
}

function matchingModelOverride(
  settings: HostSettings,
  model: Model<Api> | undefined,
): { key: string; value: UnknownRecord } | undefined {
  if (!model) return undefined;
  const overrides = settings.compaction?.modelOverrides;
  if (!overrides) return undefined;
  const key = modelKey(model);
  if (!Object.prototype.hasOwnProperty.call(overrides, key)) return undefined;
  const value: unknown = overrides[key];
  return isRecord(value) ? { key, value } : undefined;
}

function resolveNativeKeep(
  settings: HostSettings,
  model: Model<Api> | undefined,
): { value: unknown; field: string; fromModelOverride: boolean } {
  const override = matchingModelOverride(settings, model);
  if (override && hasOwn(override.value, "keepRecentTokens") && override.value.keepRecentTokens !== undefined) {
    return {
      value: override.value.keepRecentTokens,
      field: `compaction.modelOverrides[${JSON.stringify(override.key)}].keepRecentTokens`,
      fromModelOverride: true,
    };
  }
  return {
    value: settings.compaction?.keepRecentTokens,
    field: "compaction.keepRecentTokens",
    fromModelOverride: false,
  };
}

/** Resolve native keepRecentTokens: matching provider/id override, then ordinary setting. */
export function resolveNativeKeepRecentTokens(
  settings: HostSettings,
  model?: Model<Api>,
): number | undefined {
  const resolved = resolveNativeKeep(settings, model).value;
  return typeof resolved === "number" ? resolved : undefined;
}

/**
 * Actionable warnings for Pi host settings the extension cannot change.
 * Callers deduplicate signatures per session.
 */
export function setupWarnings(settings: HostSettings, model: Model<Api> | undefined): string[] {
  const warnings: string[] = [];

  if (!nativeAutoDisabled(settings)) {
    warnings.push(
      'Pi native automatic compaction is still active ("compaction.enabled" is not false). Set "compaction.enabled": false in Pi\'s global or trusted project settings.json; customized automatic and overflow compaction are paused until then.',
    );
  }

  const keep = resolveNativeKeep(settings, model);
  if (keep.value !== 0) {
    const current =
      keep.value === undefined
        ? `currently unset, so Pi uses its native default${keep.fromModelOverride ? " or ordinary setting" : ""}`
        : `currently ${String(keep.value)}`;
    warnings.push(
      `Pi native manual-compaction retention can exit before this extension's hook (${keep.field} is ${current}). Set "${keep.field}": 0 in Pi's global or trusted project settings.json so /compact and ctx.compact() reach the customized compaction hook.`,
    );
  }

  return warnings;
}
