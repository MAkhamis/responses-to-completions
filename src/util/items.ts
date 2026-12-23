import type { ConversationItem } from "../store/store.js";

/**
 * An `mcp_call` without the SDK's own `call_id`, which OpenAI rejects as an
 * unknown field. Any other item is returned as it is — on a `function_call`,
 * `call_id` belongs to the API.
 */
export function withoutPrivateCallId(item: ConversationItem): ConversationItem {
  if (item.type !== "mcp_call" || item.call_id === undefined) return item;
  const { call_id: _callId, ...rest } = item;
  return rest;
}
