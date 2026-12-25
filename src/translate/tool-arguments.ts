/**
 * The arguments of a tool call as the JSON object they have to be, or what
 * is wrong with them. A model writes them token by token, so they can be
 * malformed, or cut short by an output limit or a dropped connection.
 */
export function parseToolArguments(
  raw: string | null | undefined,
): { args: Record<string, unknown> } | { problem: string } {
  const text = raw?.trim();
  // How models call a tool that takes no arguments.
  if (!text || text === "null") return { args: {} };
  let value: unknown;
  try {
    value = JSON.parse(text);
  } catch (err) {
    return { problem: `not valid JSON (${(err as Error).message})` };
  }
  if (typeof value !== "object" || value === null || Array.isArray(value)) {
    return { problem: "not a JSON object" };
  }
  return { args: value as Record<string, unknown> };
}

/**
 * The arguments as they go back out in the message history. Many hosts parse
 * them and refuse the whole request when that fails, so a call whose
 * arguments are unusable is replayed without any; the tool message that
 * follows it says what was wrong.
 */
export function replayableToolArguments(
  raw: string | null | undefined,
): string {
  const parsed = parseToolArguments(raw);
  return raw && "args" in parsed && Object.keys(parsed.args).length
    ? raw
    : "{}";
}
