import type {
  ChatFunctionTool,
  ChatServerTool,
  ChatMessage,
  ChatToolCall,
  ChatToolChoice,
  CompletionsContentPart,
  ReasoningDetail,
} from "../types/completions.js";
import type {
  CreateResponseRequest,
  FunctionCallItem,
  FunctionCallOutputItem,
  InputItem,
  InputMessageItem,
  McpCallItem,
  OutputItem,
  ReasoningItem,
  ResponseTextFormat,
  ToolChoice,
  ToolDef,
  OpenRouterServerToolDef,
  OpenRouterWebSearchParameters,
  WebSearchToolDef,
} from "../types/responses.js";
import type { ConversationItem } from "../store/store.js";
import { replayableToolArguments } from "./tool-arguments.js";

/**
 * Flattens Responses-API items (history from store + new input) into a
 * chat-completions messages[] array, in chronological order.
 *
 * Mapping rules:
 *   input message (user/system/dev/assistant) → same role + content
 *   function_call (from assistant)            → assistant message with tool_calls
 *   function_call_output (from user)          → tool message (role="tool")
 *   mcp_call (already-executed server-side)   → assistant message with tool_calls
 *                                                + tool message with the result
 *   mcp_list_tools                            → (omitted — the tools array itself
 *                                                carries the definitions)
 *   reasoning                                 → (omitted — backend models don't
 *                                                consume reasoning items the way
 *                                                Responses-native ones do)
 *
 * Consecutive assistant tool_calls are merged into a single assistant message
 * so the chat-completions backend sees the shape it expects.
 *
 * An mcp_call belongs in the history as much as a function_call does. A turn
 * that can't see which tools the earlier ones called has only their closing
 * text to go by, and imitates that text instead of calling the tool.
 *
 * A call nobody answered is given an answer that says so. Several hosts
 * refuse a history with an open call in it, which would leave a conversation
 * that holds one unusable from then on.
 */
export function itemsToMessages(
  history: ConversationItem[],
  newInput: string | InputItem[] | undefined,
  instructions: string | undefined,
  model?: string,
): ChatMessage[] {
  const msgs: ChatMessage[] = [];

  if (instructions) {
    msgs.push({ role: "system", content: instructions });
  }

  const fresh = normalizeInput(newInput);
  for (const item of fresh) assertUsableImageParts(item);
  const all: ConversationItem[] = [...history, ...fresh];

  let pendingEncrypted: ReasoningDetail[] | null = null;
  for (const item of all) {
    pendingEncrypted = pushItem(msgs, item, pendingEncrypted, model);
  }
  return answerOpenCalls(msgs);
}

/** Follows every tool call that has no result with one that says so. */
function answerOpenCalls(msgs: ChatMessage[]): ChatMessage[] {
  const answered = new Set(
    msgs.map((msg) => (msg.role === "tool" ? msg.tool_call_id : undefined)),
  );
  return msgs.flatMap((msg) => {
    const open =
      msg.role === "assistant"
        ? (msg.tool_calls ?? []).filter((call) => !answered.has(call.id))
        : [];
    return [
      msg,
      ...open.map((call): ChatMessage => ({
        role: "tool",
        tool_call_id: call.id,
        content: "This call was never answered, so it has no result.",
      })),
    ];
  });
}

/**
 * Rejects an `input_image` the caller just passed that carries only `file_id`,
 * naming the carriers that do work. Applied to fresh input only, and only on
 * `role: "user"` — every other role has its content flattened to text, so an
 * image there was never going to be sent either way.
 */
function assertUsableImageParts(item: InputItem): void {
  const t = (item as { type?: string }).type;
  if (t && t !== "message") return;
  const m = item as InputMessageItem;
  const role = m.role === "developer" ? "system" : m.role;
  if (role !== "user" || !Array.isArray(m.content)) return;
  for (const c of m.content) {
    if (!c || typeof c !== "object") continue;
    if ((c as { type?: string }).type !== "input_image") continue;
    const img = c as { image_url?: string; file_id?: string };
    if (!img.image_url && img.file_id) {
      throw new Error(
        'input_image: chat-completions backends take images by `image_url` (https or data URI) — `file_id` cannot be forwarded. Inline the image as a data URI, or use OpenAI\'s Responses endpoint (`endpoint: "responses"`).',
      );
    }
  }
}

function normalizeInput(input: string | InputItem[] | undefined): InputItem[] {
  if (input === undefined) return [];
  if (typeof input === "string") {
    return [{ type: "message", role: "user", content: input }];
  }
  return input;
}

function pushItem(
  msgs: ChatMessage[],
  item: ConversationItem,
  pendingEncrypted: ReasoningDetail[] | null,
  model?: string,
): ReasoningDetail[] | null {
  const t = (item as { type?: string }).type;

  if (t === "reasoning") {
    const r = item as ReasoningItem;
    if (r.encrypted_content && r.model && model && r.model === model) {
      try {
        return JSON.parse(r.encrypted_content) as ReasoningDetail[];
      } catch {}
    }
    return pendingEncrypted;
  }

  // Message item (input or output).
  if (!t || t === "message") {
    const m = item as InputMessageItem;
    const content = messageContentToChatContent(m.content);
    const role = m.role === "developer" ? "system" : m.role;
    if (role === "tool") return pendingEncrypted; // handled via function_call_output
    const safeContent =
      typeof content === "string" || role === "user"
        ? content
        : content.map((p) => (p.type === "text" ? p.text : "")).join("");
    const msg: ChatMessage = {
      role: role as "system" | "user" | "assistant",
      content: safeContent,
    } as ChatMessage;
    if (role === "assistant" && pendingEncrypted) {
      (msg as { reasoning_details?: ReasoningDetail[] }).reasoning_details =
        pendingEncrypted;
    }
    msgs.push(msg);
    return null;
  }

  if (t === "function_call") {
    const fc = item as FunctionCallItem;
    pushToolCall(msgs, fc.call_id, fc, pendingEncrypted);
    return null;
  }

  if (t === "mcp_call") {
    const call = item as McpCallItem;
    const callId = replayedCallId(call) ?? `call_${msgs.length}`;
    pushToolCall(msgs, callId, call, pendingEncrypted);
    msgs.push({
      role: "tool",
      tool_call_id: callId,
      content: call.output ?? errorText(call.error),
    });
    return null;
  }

  if (t === "function_call_output") {
    const fo = item as FunctionCallOutputItem;
    msgs.push({
      role: "tool",
      tool_call_id: fo.call_id,
      content: fo.output ?? "",
    });
    return pendingEncrypted;
  }

  return pendingEncrypted;
}

/** Adds a tool call to the trailing assistant message, or opens one for it. */
function pushToolCall(
  msgs: ChatMessage[],
  id: string,
  call: Pick<FunctionCallItem, "name" | "arguments">,
  pendingEncrypted: ReasoningDetail[] | null,
): void {
  const toolCall: ChatToolCall = {
    id,
    type: "function",
    function: {
      name: call.name,
      arguments: replayableToolArguments(call.arguments),
    },
  };
  let tail = msgs[msgs.length - 1];
  if (tail?.role !== "assistant") {
    tail = { role: "assistant", content: null };
    msgs.push(tail);
  }
  tail.tool_calls = [...(tail.tool_calls ?? []), toolCall];
  if (tail.content === undefined) tail.content = null;
  if (pendingEncrypted) {
    (tail as { reasoning_details?: ReasoningDetail[] }).reasoning_details =
      pendingEncrypted;
  }
}

/** The longest tool-call id OpenAI's chat completions accept. */
const MAX_TOOL_CALL_ID_LENGTH = 40;

/**
 * The id a replayed `mcp_call` goes out under: the tool call it answered, or
 * — for an item that never had one — its own id, cut to a length every
 * backend takes. Only the item itself decides it, so the replayed prefix is
 * the same on every turn and stays cacheable.
 */
function replayedCallId(call: McpCallItem): string | undefined {
  return call.call_id ?? call.id?.slice(-MAX_TOOL_CALL_ID_LENGTH);
}

/** Text for the model. OpenAI reports an error object where this SDK writes a string. */
function errorText(error: unknown): string {
  if (error === null || error === undefined) return "";
  return typeof error === "string" ? error : JSON.stringify(error);
}

/**
 * Text-only content flattens to a plain string; content with `input_image`
 * or `input_file` parts becomes a chat-completions multimodal content array
 * so images (vision models) and documents (file-parsing backends) survive
 * the translation.
 */
function messageContentToChatContent(
  content: InputMessageItem["content"] | OutputItem[],
): string | CompletionsContentPart[] {
  if (typeof content === "string") return content;
  if (!Array.isArray(content)) return "";
  const parts: CompletionsContentPart[] = [];
  let hasNonText = false;
  for (const c of content) {
    if (!c || typeof c !== "object") continue;
    const type = (c as { type?: string }).type;
    if (type === "input_text" || type === "output_text") {
      parts.push({ type: "text", text: (c as { text?: string }).text ?? "" });
    } else if (type === "refusal") {
      parts.push({
        type: "text",
        text: (c as { refusal?: string }).refusal ?? "",
      });
    } else if (type === "input_image") {
      const img = c as {
        image_url?: string;
        file_id?: string;
        detail?: "auto" | "low" | "high";
      };
      if (img.image_url) {
        hasNonText = true;
        parts.push({
          type: "image_url",
          image_url: {
            url: img.image_url,
            ...(img.detail ? { detail: img.detail } : {}),
          },
        });
      }
      // A `file_id` with no `image_url` has nothing a chat-completions backend
      // can fetch, so there is no part to emit. Fresh input never reaches here
      // — `assertUsableImageParts` rejects it up front with the alternatives.
    } else if (type === "input_file") {
      const f = c as {
        file_id?: string;
        file_url?: string;
        file_data?: string;
        filename?: string;
      };
      // Chat-completions carries documents in `file.file_data` (base64) or by
      // `file_id`; a plain URL in `file_data` is an OpenRouter file-parser
      // extension, and OpenAICompatAdapter rejects it before sending. A part
      // with neither has nothing to send — skip it.
      const fileData = f.file_data ?? f.file_url;
      if (fileData || f.file_id) {
        hasNonText = true;
        parts.push({
          type: "file",
          file: {
            ...(f.filename ? { filename: f.filename } : {}),
            ...(fileData ? { file_data: fileData } : {}),
            ...(f.file_id ? { file_id: f.file_id } : {}),
          },
        });
      }
    }
  }
  if (!hasNonText) {
    return parts.map((p) => (p.type === "text" ? p.text : "")).join("");
  }
  return parts;
}

export function translateTools(
  tools: ToolDef[] | undefined,
): ChatFunctionTool[] | undefined {
  if (!tools || tools.length === 0) return undefined;
  const out: ChatFunctionTool[] = [];
  for (const t of tools) {
    if (t.type === "function") {
      out.push({
        type: "function",
        function: {
          name: t.name,
          description: t.description,
          parameters: t.parameters,
          ...(t.strict !== undefined ? { strict: t.strict } : {}),
        },
      });
    }
    // MCP tools are expanded separately into function tools by the agent loop
    // after mcp_list_tools is resolved; they don't pass through here.
  }
  return out.length ? out : undefined;
}

const isWebSearchTool = (t: ToolDef): t is WebSearchToolDef =>
  t.type === "web_search" ||
  t.type === "web_search_2025_08_26" ||
  t.type === "web_search_preview" ||
  t.type === "web_search_preview_2025_03_11";

const isOpenRouterServerTool = (t: ToolDef): t is OpenRouterServerToolDef =>
  typeof t.type === "string" && t.type.startsWith("openrouter:");

/** Hosted `web_search` options → `openrouter:web_search` parameters. */
export function webSearchToOpenRouterParameters(
  t: WebSearchToolDef,
): OpenRouterWebSearchParameters {
  const location = t.user_location
    ? Object.fromEntries(
        (["city", "region", "country", "timezone"] as const)
          .filter((k) => t.user_location?.[k])
          .map((k) => [k, t.user_location![k] as string]),
      )
    : undefined;
  return {
    ...(t.search_context_size
      ? { search_context_size: t.search_context_size }
      : {}),
    ...(t.filters?.allowed_domains?.length
      ? { allowed_domains: [...t.filters.allowed_domains] }
      : {}),
    ...(location && Object.keys(location).length
      ? { user_location: location }
      : {}),
  };
}

/**
 * Provider-run tools for a chat-completions request. OpenRouter runs its
 * `openrouter:*` server tools for any tool-calling model, so they are
 * forwarded verbatim and a hosted `web_search` is mapped onto
 * `openrouter:web_search`. No other chat-completions backend can run them:
 * rather than silently answering without the tool, the request is refused —
 * reach OpenAI's hosted tools through `endpoint: "responses"` instead.
 */
export function translateServerTools(
  tools: ToolDef[] | undefined,
  backendName: string,
): ChatServerTool[] {
  const out: ChatServerTool[] = [];
  for (const t of tools ?? []) {
    const hosted = isWebSearchTool(t);
    if (!hosted && !isOpenRouterServerTool(t)) continue;
    if (backendName !== "openrouter") {
      throw new Error(
        `${t.type}: backend "${backendName}" cannot run provider tools on /chat/completions. Use source "openRouter", or a native Responses endpoint (endpoint: "responses") for OpenAI's hosted web search.`,
      );
    }
    if (hosted) {
      const parameters = webSearchToOpenRouterParameters(t);
      out.push({
        type: "openrouter:web_search",
        ...(Object.keys(parameters).length ? { parameters } : {}),
      });
    } else {
      out.push({
        type: t.type,
        ...(t.parameters ? { parameters: { ...t.parameters } } : {}),
      });
    }
  }
  return out;
}

export function translateToolChoice(
  tc: ToolChoice | undefined,
): ChatToolChoice | undefined {
  if (tc === undefined) return undefined;
  if (typeof tc === "string") return tc;
  if (tc.type === "function")
    return { type: "function", function: { name: tc.name } };
  // MCP tool choice — the agent loop enforces this when selecting tools.
  return "auto";
}

export function translateResponseFormat(
  text: CreateResponseRequest["text"],
): NonNullable<CreateResponseRequest["text"]> extends {
  format?: ResponseTextFormat;
}
  ? import("../types/completions.js").ChatCompletionRequest["response_format"]
  : undefined {
  const fmt = text?.format;
  if (!fmt || fmt.type === "text") return undefined;
  if (fmt.type === "json_object") return { type: "json_object" } as const;
  if (fmt.type === "json_schema") {
    return {
      type: "json_schema",
      json_schema: {
        name: fmt.name,
        schema: fmt.schema,
        ...(fmt.strict !== undefined ? { strict: fmt.strict } : {}),
      },
    } as const;
  }
  return undefined;
}
