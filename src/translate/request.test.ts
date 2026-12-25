import { describe, expect, it } from "vitest";
import { itemsToMessages } from "./request.js";
import type { InputItem, McpCallItem } from "../types/responses.js";

describe("itemsToMessages content translation", () => {
  it("flattens text-only content parts to a plain string", () => {
    const input: InputItem[] = [
      {
        type: "message",
        role: "user",
        content: [
          { type: "input_text", text: "hello " },
          { type: "input_text", text: "world" },
        ],
      },
    ];
    const msgs = itemsToMessages([], input, undefined);
    expect(msgs).toEqual([{ role: "user", content: "hello world" }]);
  });

  it("keeps input_image parts on user messages as multimodal content", () => {
    const input: InputItem[] = [
      {
        type: "message",
        role: "user",
        content: [
          { type: "input_text", text: "Extract the invoice." },
          { type: "input_image", image_url: "https://cdn.example/a.jpg" },
        ],
      },
    ];
    const msgs = itemsToMessages([], input, undefined);
    expect(msgs).toHaveLength(1);
    expect(msgs[0].role).toBe("user");
    expect(msgs[0].content).toEqual([
      { type: "text", text: "Extract the invoice." },
      { type: "image_url", image_url: { url: "https://cdn.example/a.jpg" } },
    ]);
  });

  it("forwards image detail when present", () => {
    const input: InputItem[] = [
      {
        type: "message",
        role: "user",
        content: [
          {
            type: "input_image",
            image_url: "https://cdn.example/a.jpg",
            detail: "high",
          },
        ],
      },
    ];
    const msgs = itemsToMessages([], input, undefined);
    expect(msgs[0].content).toEqual([
      {
        type: "image_url",
        image_url: { url: "https://cdn.example/a.jpg", detail: "high" },
      },
    ]);
  });

  it("flattens image parts to text on non-user roles", () => {
    const input: InputItem[] = [
      {
        type: "message",
        role: "system",
        content: [
          { type: "input_text", text: "instructions" },
          { type: "input_image", image_url: "https://cdn.example/a.jpg" },
        ],
      },
    ];
    const msgs = itemsToMessages([], input, undefined);
    expect(msgs).toEqual([{ role: "system", content: "instructions" }]);
  });

  it("throws on an input_image carried only by file_id", () => {
    const input: InputItem[] = [
      {
        type: "message",
        role: "user",
        content: [
          { type: "input_text", text: "just text" },
          { type: "input_image", file_id: "file_123" },
        ],
      },
    ];
    expect(() => itemsToMessages([], input, undefined)).toThrow(
      /`file_id` cannot be forwarded/,
    );
  });

  it("keeps input_file parts on user messages as chat file parts", () => {
    const input: InputItem[] = [
      {
        type: "message",
        role: "user",
        content: [
          { type: "input_text", text: "Summarize this document." },
          {
            type: "input_file",
            file_url: "https://cdn.example/contract.pdf",
            filename: "contract.pdf",
          },
        ],
      },
    ];
    const msgs = itemsToMessages([], input, undefined);
    expect(msgs).toHaveLength(1);
    expect(msgs[0].role).toBe("user");
    expect(msgs[0].content).toEqual([
      { type: "text", text: "Summarize this document." },
      {
        type: "file",
        file: {
          filename: "contract.pdf",
          file_data: "https://cdn.example/contract.pdf",
        },
      },
    ]);
  });

  it("a file-only user message keeps the file part instead of flattening to an empty string", () => {
    const input: InputItem[] = [
      {
        type: "message",
        role: "user",
        content: [
          { type: "input_file", file_url: "https://cdn.example/report.pdf" },
        ],
      },
    ];
    const msgs = itemsToMessages([], input, undefined);
    expect(msgs[0].content).toEqual([
      { type: "file", file: { file_data: "https://cdn.example/report.pdf" } },
    ]);
  });

  it("prefers file_data over file_url and forwards file_id", () => {
    const input: InputItem[] = [
      {
        type: "message",
        role: "user",
        content: [
          {
            type: "input_file",
            file_data: "data:application/pdf;base64,AAAA",
            file_url: "https://cdn.example/ignored.pdf",
          },
          { type: "input_file", file_id: "file-123" },
        ],
      },
    ];
    const msgs = itemsToMessages([], input, undefined);
    expect(msgs[0].content).toEqual([
      { type: "file", file: { file_data: "data:application/pdf;base64,AAAA" } },
      { type: "file", file: { file_id: "file-123" } },
    ]);
  });

  it("flattens file parts to text on non-user roles", () => {
    const input: InputItem[] = [
      {
        type: "message",
        role: "system",
        content: [
          { type: "input_text", text: "instructions" },
          { type: "input_file", file_url: "https://cdn.example/a.pdf" },
        ],
      },
    ];
    const msgs = itemsToMessages([], input, undefined);
    expect(msgs).toEqual([{ role: "system", content: "instructions" }]);
  });

  it("skips input_file parts with nothing to send", () => {
    const input: InputItem[] = [
      {
        type: "message",
        role: "user",
        content: [
          { type: "input_text", text: "just text" },
          { type: "input_file", filename: "ghost.pdf" },
        ],
      },
    ];
    const msgs = itemsToMessages([], input, undefined);
    expect(msgs).toEqual([{ role: "user", content: "just text" }]);
  });
});

describe("itemsToMessages encrypted reasoning replay", () => {
  const encrypted = JSON.stringify([
    { type: "reasoning.encrypted", data: "opaque-blob" },
  ]);
  const history = (model?: string) => [
    { type: "message" as const, role: "user" as const, content: "hi" },
    {
      type: "reasoning" as const,
      id: "rs_1",
      status: "completed" as const,
      content: [],
      encrypted_content: encrypted,
      ...(model ? { model } : {}),
    },
    {
      type: "message" as const,
      id: "msg_1",
      role: "assistant" as const,
      status: "completed" as const,
      content: [
        { type: "output_text" as const, text: "hello", annotations: [] },
      ],
    },
  ];

  it("replays encrypted reasoning when the model matches", () => {
    const msgs = itemsToMessages(
      history("openai/gpt-5.4-mini"),
      undefined,
      undefined,
      "openai/gpt-5.4-mini",
    );
    const assistant = msgs.find((m) => m.role === "assistant") as {
      reasoning_details?: unknown[];
    };
    expect(assistant.reasoning_details).toEqual(JSON.parse(encrypted));
  });

  it("drops encrypted reasoning when the conversation switched models", () => {
    const msgs = itemsToMessages(
      history("openai/gpt-5.4-mini"),
      undefined,
      undefined,
      "google/gemini-3.1-flash-lite",
    );
    const assistant = msgs.find((m) => m.role === "assistant");
    expect(assistant).not.toHaveProperty("reasoning_details");
  });

  it("drops unstamped (legacy) encrypted reasoning", () => {
    const msgs = itemsToMessages(
      history(undefined),
      undefined,
      undefined,
      "openai/gpt-5.4-mini",
    );
    const assistant = msgs.find((m) => m.role === "assistant");
    expect(assistant).not.toHaveProperty("reasoning_details");
  });
});

describe("itemsToMessages MCP call replay", () => {
  const user = (text: string) => ({
    type: "message" as const,
    role: "user" as const,
    content: text,
  });
  const assistant = (text: string) => ({
    type: "message" as const,
    id: "msg_1",
    role: "assistant" as const,
    status: "completed" as const,
    content: [{ type: "output_text" as const, text, annotations: [] }],
  });
  const mcpCall = (over: Partial<McpCallItem> = {}): McpCallItem => ({
    type: "mcp_call",
    id: "mcp_1",
    call_id: "call_1",
    server_label: "docs",
    name: "lookup",
    arguments: '{"q":"tea"}',
    output: "3 variants",
    error: null,
    approval_request_id: null,
    ...over,
  });
  const toolCall = (id: string) => ({
    id,
    type: "function",
    function: { name: "lookup", arguments: '{"q":"tea"}' },
  });

  it("replays the tool calls of earlier turns with their results", () => {
    const msgs = itemsToMessages(
      [
        user("which teas?"),
        mcpCall(),
        mcpCall({ id: "mcp_2", call_id: "call_2", output: "in stock" }),
        assistant("Three."),
      ],
      "and coffee?",
      undefined,
    );

    expect(msgs).toEqual([
      { role: "user", content: "which teas?" },
      { role: "assistant", content: null, tool_calls: [toolCall("call_1")] },
      { role: "tool", tool_call_id: "call_1", content: "3 variants" },
      { role: "assistant", content: null, tool_calls: [toolCall("call_2")] },
      { role: "tool", tool_call_id: "call_2", content: "in stock" },
      { role: "assistant", content: "Three." },
      { role: "user", content: "and coffee?" },
    ]);
  });

  it("keeps the text said before the call on the same assistant message", () => {
    const msgs = itemsToMessages(
      [user("which teas?"), assistant("Let me look."), mcpCall()],
      undefined,
      undefined,
    );

    expect(msgs[1]).toEqual({
      role: "assistant",
      content: "Let me look.",
      tool_calls: [toolCall("call_1")],
    });
    expect(msgs[2]).toMatchObject({ role: "tool", tool_call_id: "call_1" });
  });

  it("reports a failed call with its error, whatever shape it was stored in", () => {
    const [, , asText] = itemsToMessages(
      [user("q"), mcpCall({ output: null, error: "timed out" })],
      undefined,
      undefined,
    );
    // The shape OpenAI stores on its own `mcp_call` items.
    const providerError = { type: "mcp_tool_execution_error", content: [] };
    const [, , asObject] = itemsToMessages(
      [
        user("q"),
        mcpCall({ output: null, error: providerError as unknown as string }),
      ],
      undefined,
      undefined,
    );

    expect(asText.content).toBe("timed out");
    expect(asObject.content).toBe(JSON.stringify(providerError));
  });

  it("derives an id a chat backend accepts when the item has no call id", () => {
    // OpenAI issues longer item ids than the 40 characters it takes back as a
    // tool-call id.
    const id = `mcp_${"0123456789".repeat(5)}`;
    const msgs = itemsToMessages(
      [user("q"), mcpCall({ id, call_id: undefined })],
      undefined,
      undefined,
    );

    const call = msgs[1] as { tool_calls: Array<{ id: string }> };
    const result = msgs[2] as { tool_call_id: string };
    expect(call.tool_calls[0].id).toHaveLength(40);
    expect(result.tool_call_id).toBe(call.tool_calls[0].id);
  });

  it("gives the call the reasoning that led to it", () => {
    const encrypted = JSON.stringify([
      { type: "reasoning.encrypted", data: "opaque-blob", id: "call_1" },
    ]);
    const msgs = itemsToMessages(
      [
        user("q"),
        {
          type: "reasoning",
          id: "rs_1",
          encrypted_content: encrypted,
          model: "m",
        },
        mcpCall(),
        assistant("Three."),
      ],
      undefined,
      undefined,
      "m",
    );

    expect(msgs[1]).toMatchObject({
      tool_calls: [{ id: "call_1" }],
      reasoning_details: JSON.parse(encrypted),
    });
    expect(msgs[3]).not.toHaveProperty("reasoning_details");
  });
});

describe("itemsToMessages tool calls no host would refuse", () => {
  const call = (id: string, args = "{}") => ({
    type: "function_call" as const,
    call_id: id,
    name: "lookup",
    arguments: args,
  });
  const user = (content: string) => ({
    type: "message" as const,
    role: "user" as const,
    content,
  });

  it("answers a call that was left open, right behind it", () => {
    const msgs = itemsToMessages(
      [user("hi"), call("call_1"), user("never mind")],
      "hello?",
      undefined,
    );

    expect(msgs.map((m) => m.role)).toEqual([
      "user",
      "assistant",
      "tool",
      "user",
      "user",
    ]);
    expect(msgs[2]).toEqual({
      role: "tool",
      tool_call_id: "call_1",
      content: "This call was never answered, so it has no result.",
    });
  });

  it("answers only the open one of several", () => {
    const msgs = itemsToMessages(
      [user("hi"), call("call_1"), call("call_2")],
      [
        { type: "function_call_output", call_id: "call_1", output: "42" },
        user("go on"),
      ],
      undefined,
    );

    expect(
      msgs.flatMap((m) => (m.role === "tool" ? [m.tool_call_id] : [])).sort(),
    ).toEqual(["call_1", "call_2"]);
    expect(msgs.map((m) => m.role)).toEqual([
      "user",
      "assistant",
      "tool",
      "tool",
      "user",
    ]);
    expect(msgs).toContainEqual({
      role: "tool",
      tool_call_id: "call_1",
      content: "42",
    });
  });

  it("leaves a call the new input answers as it is", () => {
    const msgs = itemsToMessages(
      [user("hi"), call("call_1")],
      [{ type: "function_call_output", call_id: "call_1", output: "42" }],
      undefined,
    );

    expect(msgs.filter((m) => m.role === "tool")).toEqual([
      { role: "tool", tool_call_id: "call_1", content: "42" },
    ]);
  });

  it.each([
    ['{"q":"abc"}', '{"q":"abc"}'],
    ['{"q":"ab', "{}"],
    ["", "{}"],
    ["[1]", "{}"],
  ])("replays the arguments %j as %j", (stored, sent) => {
    const msgs = itemsToMessages([call("call_1", stored)], "hi", undefined);

    expect(msgs[0]).toMatchObject({
      tool_calls: [{ function: { arguments: sent } }],
    });
  });
});
