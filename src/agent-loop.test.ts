import { beforeEach, describe, expect, it, vi } from "vitest";
import { AgentLoop, mergeUsage } from "./agent-loop.js";
import type { BackendAdapter } from "./backend/adapter.js";
import type {
  ChatCompletionChunk,
  ChatCompletionRequest,
  ChatCompletionResponse,
} from "./types/completions.js";
import type {
  CreateResponseRequest,
  InputItem,
} from "./types/responses.js";
import type { ConversationItem } from "./store/store.js";

const completion = (text = "ok"): ChatCompletionResponse => ({
  id: "chatcmpl-1",
  object: "chat.completion",
  created: 1,
  model: "test-model",
  choices: [
    {
      index: 0,
      message: { role: "assistant", content: text },
      finish_reason: "stop",
    },
  ],
  usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 },
});

const captureBackend = (captured: ChatCompletionRequest[]): BackendAdapter => ({
  name: "capture",
  mode: "completions",
  complete: async (req) => {
    captured.push(req);
    return completion();
  },
});

describe("buildChatRequest translation (via AgentLoop.run)", () => {
  it("translates reasoning.effort to reasoning_effort and drops the reasoning object", async () => {
    const captured: ChatCompletionRequest[] = [];
    const agent = new AgentLoop({ backend: captureBackend(captured) });

    await agent.run({
      request: {
        model: "test-model",
        input: "hi",
        reasoning: { effort: "minimal", summary: "auto" },
      },
      history: [],
    });

    expect(captured).toHaveLength(1);
    expect(captured[0].reasoning_effort).toBe("minimal");
    expect(captured[0]).not.toHaveProperty("reasoning");
  });

  it("omits reasoning_effort when reasoning has no effort", async () => {
    const captured: ChatCompletionRequest[] = [];
    const agent = new AgentLoop({ backend: captureBackend(captured) });

    await agent.run({
      request: {
        model: "test-model",
        input: "hi",
        reasoning: { summary: "auto" },
      },
      history: [],
    });

    expect(captured[0]).not.toHaveProperty("reasoning_effort");
    expect(captured[0]).not.toHaveProperty("reasoning");
  });

  it("forwards service_tier to the chat-completions request", async () => {
    const captured: ChatCompletionRequest[] = [];
    const agent = new AgentLoop({ backend: captureBackend(captured) });

    await agent.run({
      request: { model: "test-model", input: "hi", service_tier: "flex" },
      history: [],
    });

    expect(captured[0].service_tier).toBe("flex");
  });

  it("leaves service_tier off the request when the client didn't set it", async () => {
    const captured: ChatCompletionRequest[] = [];
    const agent = new AgentLoop({ backend: captureBackend(captured) });

    await agent.run({
      request: { model: "test-model", input: "hi" },
      history: [],
    });

    expect(captured[0]).not.toHaveProperty("service_tier");
  });

  it("carries the backend's billed cost into the run usage", async () => {
    const backend: BackendAdapter = {
      name: "cost-backend",
      mode: "completions",
      complete: async () => ({
        ...completion(),
        usage: {
          prompt_tokens: 10,
          completion_tokens: 5,
          total_tokens: 15,
          cost: 0.00123,
          cost_details: {
            upstream_inference_prompt_cost: 0.0005,
            upstream_inference_completions_cost: 0.00073,
          },
        },
      }),
    };
    const agent = new AgentLoop({ backend });

    const result = await agent.run({
      request: { model: "test-model", input: "hi" },
      history: [],
    });

    expect(result.usage).toEqual({
      input_tokens: 10,
      output_tokens: 5,
      total_tokens: 15,
      cost: 0.00123,
      cost_details: {
        upstream_inference_prompt_cost: 0.0005,
        upstream_inference_completions_cost: 0.00073,
      },
    });
  });
});

describe("mergeUsage token details", () => {
  it("sums cache reads and writes across iterations", () => {
    const merged = mergeUsage(
      {
        input_tokens: 100,
        output_tokens: 10,
        total_tokens: 110,
        input_tokens_details: { cached_tokens: 0, cache_write_tokens: 96 },
        output_tokens_details: { reasoning_tokens: 4 },
      },
      {
        input_tokens: 120,
        output_tokens: 8,
        total_tokens: 128,
        input_tokens_details: { cached_tokens: 96, cache_write_tokens: 16 },
        output_tokens_details: { reasoning_tokens: 2 },
      },
    );

    expect(merged).toEqual({
      input_tokens: 220,
      output_tokens: 18,
      total_tokens: 238,
      input_tokens_details: { cached_tokens: 96, cache_write_tokens: 112 },
      output_tokens_details: { reasoning_tokens: 6 },
    });
  });

  it("keeps details reported by only one iteration", () => {
    const merged = mergeUsage(
      { input_tokens: 5, output_tokens: 1, total_tokens: 6 },
      {
        input_tokens: 7,
        output_tokens: 1,
        total_tokens: 8,
        input_tokens_details: { cached_tokens: 4, cache_write_tokens: 3 },
      },
    );

    expect(merged?.input_tokens_details).toEqual({
      cached_tokens: 4,
      cache_write_tokens: 3,
    });
  });

  it("omits details entirely when neither iteration reports them", () => {
    const merged = mergeUsage(
      { input_tokens: 5, output_tokens: 1, total_tokens: 6 },
      { input_tokens: 7, output_tokens: 1, total_tokens: 8 },
    );

    expect(merged).not.toHaveProperty("input_tokens_details");
    expect(merged).not.toHaveProperty("output_tokens_details");
  });
});

describe("responses pass-through request building", () => {
  const passthroughBackend = (
    captured: CreateResponseRequest[],
  ): BackendAdapter => ({
    name: "passthrough-capture",
    mode: "responses",
    respond: async (req) => {
      // Simulate the HTTP boundary: only JSON-serializable fields survive.
      captured.push(JSON.parse(JSON.stringify(req)) as CreateResponseRequest);
      return {
        id: "resp_1",
        object: "response",
        created_at: 1,
        status: "completed",
        error: null,
        incomplete_details: null,
        instructions: null,
        max_output_tokens: null,
        model: req.model,
        output: [],
        parallel_tool_calls: true,
        previous_response_id: null,
        conversation: null,
        temperature: null,
        tool_choice: "auto",
        tools: [],
        top_p: null,
        usage: { input_tokens: 1, output_tokens: 1, total_tokens: 2 },
        user: null,
        metadata: null,
      };
    },
  });

  it("strips signal/conversation/maxIterations, forwards store, keeps service_tier + reasoning", async () => {
    const captured: CreateResponseRequest[] = [];
    const agent = new AgentLoop({ backend: passthroughBackend(captured) });

    const ctrl = new AbortController();
    await agent.run({
      request: {
        model: "test-model",
        input: "hi",
        conversation: "conv_123",
        store: true,
        service_tier: "priority",
        reasoning: { effort: "medium", summary: "auto" },
        signal: ctrl.signal,
        maxIterations: 4,
      } as CreateResponseRequest & { signal?: AbortSignal },
      history: [],
      signal: ctrl.signal,
    });

    expect(captured).toHaveLength(1);
    const body = captured[0] as unknown as Record<string, unknown>;
    expect(body).not.toHaveProperty("signal");
    expect(body).not.toHaveProperty("maxIterations");
    expect(body).not.toHaveProperty("conversation");
    expect(body.store).toBe(true);
    expect(body).not.toHaveProperty("previous_response_id");
    expect(body.service_tier).toBe("priority");
    expect(body.reasoning).toEqual({ effort: "medium", summary: "auto" });
  });

  it("drops history attachment parts that lost their carrier instead of replaying them", async () => {
    // What OpenAI's Conversations API hands back for a stored image when the
    // read did not ask for `message.input_image.image_url`: the part is still
    // there, but with nothing the provider could fetch. Forwarded as-is it
    // fails the whole turn with "Missing mutually exclusive parameters".
    const strippedImage = {
      type: "input_image",
      detail: "auto",
      file_id: null,
      image_url: null,
    };
    const history: ConversationItem[] = [
      { type: "message", role: "system", content: "You review images." },
      {
        type: "message",
        role: "user",
        content: [
          { type: "input_text", text: "Review this image" },
          strippedImage,
        ],
      } as unknown as ConversationItem,
      // An image-only message has nothing left once the part goes; an empty
      // content array is rejected too, so the item goes with it.
      {
        type: "message",
        role: "user",
        content: [strippedImage],
      } as unknown as ConversationItem,
      // A file whose data was not returned is the same shape of problem.
      {
        type: "message",
        role: "user",
        content: [
          { type: "input_text", text: "and this file" },
          { type: "input_file", file_id: null, file_url: null, file_data: null },
        ],
      } as unknown as ConversationItem,
      // Parts that still carry something are replayed untouched.
      {
        type: "message",
        role: "user",
        content: [
          { type: "input_image", image_url: "https://x/img.png", detail: "low" },
          { type: "input_image", file_id: "file_123" },
          { type: "input_file", file_data: "JVBERi0=", filename: "a.pdf" },
        ],
      } as unknown as ConversationItem,
      {
        type: "message",
        id: "msg_1",
        role: "assistant",
        status: "completed",
        content: [{ type: "output_text", text: "Looks fine." }],
      },
    ];
    const captured: CreateResponseRequest[] = [];
    const agent = new AgentLoop({ backend: passthroughBackend(captured) });

    await agent.run({
      request: { model: "test-model", input: "thanks" },
      history,
    });

    expect(captured).toHaveLength(1);
    const input = captured[0].input as InputItem[];
    expect(input).toEqual([
      { type: "message", role: "system", content: "You review images." },
      {
        type: "message",
        role: "user",
        content: [{ type: "input_text", text: "Review this image" }],
      },
      {
        type: "message",
        role: "user",
        content: [{ type: "input_text", text: "and this file" }],
      },
      {
        type: "message",
        role: "user",
        content: [
          { type: "input_image", image_url: "https://x/img.png", detail: "low" },
          { type: "input_image", file_id: "file_123" },
          { type: "input_file", file_data: "JVBERi0=", filename: "a.pdf" },
        ],
      },
      {
        type: "message",
        id: "msg_1",
        role: "assistant",
        status: "completed",
        content: [{ type: "output_text", text: "Looks fine." }],
      },
      { type: "message", role: "user", content: "thanks" },
    ]);
    expect(JSON.stringify(input)).not.toContain('"image_url":null');
  });

  it("replays an mcp_call without the call id this SDK keeps on it", async () => {
    const call = {
      type: "mcp_call" as const,
      id: "mcp_1",
      server_label: "docs",
      name: "lookup",
      arguments: "{}",
      output: "found",
      error: null,
      approval_request_id: null,
    };
    const captured: CreateResponseRequest[] = [];
    const agent = new AgentLoop({ backend: passthroughBackend(captured) });

    await agent.run({
      request: { model: "test-model", input: "thanks" },
      history: [{ ...call, call_id: "call_1" }],
    });

    expect((captured[0].input as InputItem[])[0]).toEqual(call);
  });

  it("forwards a carrier-less part in fresh input untouched, so the provider's own error surfaces", async () => {
    const captured: CreateResponseRequest[] = [];
    const agent = new AgentLoop({ backend: passthroughBackend(captured) });
    const fresh: InputItem[] = [
      {
        type: "message",
        role: "user",
        content: [
          { type: "input_text", text: "look" },
          { type: "input_image" },
        ],
      },
    ];

    await agent.run({
      request: { model: "test-model", input: fresh },
      history: [],
    });

    const input = captured[0].input as InputItem[];
    expect(input).toEqual(fresh);
  });
});

describe("served service_tier propagation", () => {
  it("surfaces the tier the backend actually served on run()", async () => {
    const agent = new AgentLoop({
      backend: {
        name: "tiered",
        mode: "completions",
        complete: async () => ({ ...completion(), service_tier: "default" }),
      },
    });

    const result = await agent.run({
      request: { model: "test-model", input: "hi", service_tier: "priority" },
      history: [],
    });

    expect(result.serviceTier).toBe("default");
  });

  it("leaves serviceTier null when the backend reports none", async () => {
    const captured: ChatCompletionRequest[] = [];
    const agent = new AgentLoop({ backend: captureBackend(captured) });

    const result = await agent.run({
      request: { model: "test-model", input: "hi", service_tier: "priority" },
      history: [],
    });

    expect(result.serviceTier).toBeNull();
  });

  it("surfaces the served tier from stream chunks", async () => {
    const chunk = (
      delta: ChatCompletionChunk["choices"][0]["delta"],
      finish: ChatCompletionChunk["choices"][0]["finish_reason"] = null,
      extra: Partial<ChatCompletionChunk> = {},
    ): ChatCompletionChunk => ({
      id: "chatcmpl-1",
      object: "chat.completion.chunk",
      created: 1,
      model: "test-model",
      choices: [{ index: 0, delta, finish_reason: finish }],
      ...extra,
    });

    const agent = new AgentLoop({
      backend: {
        name: "tiered-stream",
        mode: "completions",
        stream: async function* () {
          yield chunk({ role: "assistant", content: "he" });
          yield chunk({ content: "y" }, null, { service_tier: "default" });
          yield chunk({}, "stop");
        },
      },
    });

    const gen = agent.stream({
      request: { model: "test-model", input: "hi", service_tier: "priority" },
      history: [],
    });
    let result;
    while (true) {
      const r = await gen.next();
      if (r.done) {
        result = r.value;
        break;
      }
    }

    expect(result.serviceTier).toBe("default");
  });
});

describe("backend resolution", () => {
  const named = (name: string, hits: string[]): BackendAdapter => ({
    name,
    mode: "completions",
    complete: async () => {
      hits.push(name);
      return completion(`from-${name}`);
    },
  });

  it("runs against the backend it was constructed with", async () => {
    const hits: string[] = [];
    const agent = new AgentLoop({ backend: named("constructed", hits) });

    await agent.run({ request: { model: "m", input: "hi" }, history: [] });

    expect(hits).toEqual(["constructed"]);
  });

  it("requires a backend at construction", () => {
    // @ts-expect-error — `backend` is not optional; a loop with no backend to
    // call is not constructible, rather than failing on first use.
    expect(() => new AgentLoop({})).not.toThrow();
  });
});

// ---- maxIterations ----------------------------------------------------------

// The loop opens MCP connections itself, so the connection class is swapped for
// an in-memory fake that records every tool call it executes.
const mcpState = vi.hoisted(() => ({
  calls: [] as string[],
  args: [] as unknown[],
}));

vi.mock("./mcp/client.js", async (importOriginal) => {
  const mod = await importOriginal<typeof import("./mcp/client.js")>();
  class FakeMcpConnection {
    constructor(public readonly def: unknown) {}
    async listTools() {
      return [
        {
          name: "lookup",
          description: "Looks something up.",
          input_schema: { type: "object", properties: {} },
        },
      ];
    }
    async call(name: string, args: unknown) {
      mcpState.calls.push(name);
      mcpState.args.push(args);
      return { output: `result-${mcpState.calls.length}`, isError: false };
    }
    async close() {}
  }
  return { ...mod, McpConnection: FakeMcpConnection };
});

const mcpTool = {
  type: "mcp" as const,
  server_label: "docs",
  server_url: "https://docs.example.test/mcp",
  require_approval: "never" as const,
};

const toolCallCompletion = (n: number): ChatCompletionResponse => ({
  id: `chatcmpl-${n}`,
  object: "chat.completion",
  created: 1,
  model: "test-model",
  choices: [
    {
      index: 0,
      message: {
        role: "assistant",
        content: null,
        tool_calls: [
          {
            id: `call_${n}`,
            type: "function",
            function: { name: "lookup", arguments: "{}" },
          },
        ],
      },
      finish_reason: "tool_calls",
    },
  ],
  usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 },
});

/** A model that never stops calling the MCP tool — only the cap ends the turn. */
const relentlessBackend = (
  captured: ChatCompletionRequest[],
): BackendAdapter => ({
  name: "relentless",
  mode: "completions",
  complete: async (req) => {
    captured.push(req);
    return toolCallCompletion(captured.length);
  },
});

const streamChunk = (
  delta: ChatCompletionChunk["choices"][0]["delta"],
  finish: ChatCompletionChunk["choices"][0]["finish_reason"] = null,
): ChatCompletionChunk => ({
  id: "chatcmpl-1",
  object: "chat.completion.chunk",
  created: 1,
  model: "test-model",
  choices: [{ index: 0, delta, finish_reason: finish }],
});

describe("maxIterations", () => {
  beforeEach(() => {
    mcpState.calls.length = 0;
  });

  it("a request-level maxIterations overrides the client-level cap", async () => {
    const captured: ChatCompletionRequest[] = [];
    const agent = new AgentLoop({
      backend: relentlessBackend(captured),
      maxIterations: 5,
    });

    const result = await agent.run({
      request: {
        model: "test-model",
        input: "hi",
        tools: [mcpTool],
        maxIterations: 2,
      },
      history: [],
    });

    expect(captured).toHaveLength(2);
    expect(mcpState.calls).toHaveLength(2);
    expect(result.status).toBe("incomplete");
    expect(result.incompleteDetails).toEqual({ reason: "max_tool_calls" });
    expect(result.items.filter((it) => it.type === "mcp_call")).toHaveLength(2);
    expect(result.items.some((it) => it.type === "function_call")).toBe(false);
  });

  it("falls back to the client-level cap when the request sets none", async () => {
    const captured: ChatCompletionRequest[] = [];
    const agent = new AgentLoop({
      backend: relentlessBackend(captured),
      maxIterations: 3,
    });

    const result = await agent.run({
      request: { model: "test-model", input: "hi", tools: [mcpTool] },
      history: [],
    });

    expect(captured).toHaveLength(3);
    expect(result.status).toBe("incomplete");
  });

  it("defaults to 30 round-trips when neither the request nor the client sets one", async () => {
    const captured: ChatCompletionRequest[] = [];
    const agent = new AgentLoop({ backend: relentlessBackend(captured) });

    const result = await agent.run({
      request: { model: "test-model", input: "hi", tools: [mcpTool] },
      history: [],
    });

    expect(captured).toHaveLength(30);
    expect(result.status).toBe("incomplete");
  });

  it("is a ceiling, not a count — a turn that ends on its own is untouched", async () => {
    const captured: ChatCompletionRequest[] = [];
    const agent = new AgentLoop({
      backend: {
        name: "answers-second-time",
        mode: "completions",
        complete: async (req) => {
          captured.push(req);
          return captured.length === 1
            ? toolCallCompletion(1)
            : completion("done");
        },
      },
    });

    const result = await agent.run({
      request: {
        model: "test-model",
        input: "hi",
        tools: [mcpTool],
        maxIterations: 5,
      },
      history: [],
    });

    expect(captured).toHaveLength(2);
    expect(mcpState.calls).toHaveLength(1);
    expect(result.status).toBeUndefined();
    expect(result.incompleteDetails).toBeUndefined();
  });

  it.each([0, -1, 1.5])(
    "rejects %s as a request-level maxIterations before touching backend or MCP",
    async (bad) => {
      const captured: ChatCompletionRequest[] = [];
      const agent = new AgentLoop({ backend: relentlessBackend(captured) });

      await expect(
        agent.run({
          request: {
            model: "test-model",
            input: "hi",
            tools: [mcpTool],
            maxIterations: bad,
          },
          history: [],
        }),
      ).rejects.toThrow("`maxIterations` must be a positive integer");

      expect(captured).toHaveLength(0);
      expect(mcpState.calls).toHaveLength(0);
    },
  );

  it("honors the request-level cap when streaming", async () => {
    let calls = 0;
    const backend: BackendAdapter = {
      name: "relentless-stream",
      mode: "completions",
      stream: async function* () {
        calls++;
        yield streamChunk({
          role: "assistant",
          tool_calls: [
            {
              index: 0,
              id: `call_${calls}`,
              type: "function",
              function: { name: "lookup", arguments: "" },
            },
          ],
        });
        yield streamChunk({
          tool_calls: [{ index: 0, function: { arguments: "{}" } }],
        });
        yield streamChunk({}, "tool_calls");
      },
    };
    const agent = new AgentLoop({ backend, maxIterations: 5 });

    const gen = agent.stream({
      request: {
        model: "test-model",
        input: "hi",
        tools: [mcpTool],
        maxIterations: 2,
      },
      history: [],
    });
    const mcpCallsDone: string[] = [];
    let result;
    while (true) {
      const r = await gen.next();
      if (r.done) {
        result = r.value;
        break;
      }
      if (
        r.value.type === "response.output_item.done" &&
        r.value.item.type === "mcp_call"
      ) {
        mcpCallsDone.push(r.value.item.name);
      }
    }

    expect(calls).toBe(2);
    expect(mcpState.calls).toHaveLength(2);
    expect(mcpCallsDone).toEqual(["lookup", "lookup"]);
    expect(result.status).toBe("incomplete");
    expect(result.incompleteDetails).toEqual({ reason: "max_tool_calls" });
  });
});

describe("tool calls across turns", () => {
  beforeEach(() => {
    mcpState.calls.length = 0;
  });

  it("shows the model the tool calls of the turn before", async () => {
    const captured: ChatCompletionRequest[] = [];
    const agent = new AgentLoop({
      backend: {
        name: "looks-up-once",
        mode: "completions",
        complete: async (req) => {
          captured.push(req);
          return captured.length === 1
            ? toolCallCompletion(1)
            : completion("done");
        },
      },
    });
    const first = await agent.run({
      request: { model: "test-model", input: "look it up", tools: [mcpTool] },
      history: [],
    });

    await agent.run({
      request: { model: "test-model", input: "and again", tools: [mcpTool] },
      history: [
        { type: "message", role: "user", content: "look it up" },
        ...first.items,
      ],
    });

    // The second turn opens with exactly what the first one ended on.
    expect(captured).toHaveLength(3);
    expect(captured[2].messages).toEqual([
      ...captured[1].messages,
      { role: "assistant", content: "done" },
      { role: "user", content: "and again" },
    ]);
  });
});

// ---- calls that cannot run ---------------------------------------------------

type FinishReason = ChatCompletionResponse["choices"][0]["finish_reason"];

/** One scripted model message: text, tool calls as [name, arguments], or both. */
interface ModelMessage {
  text?: string;
  calls?: Array<[name: string, args: string]>;
  /** Defaults to what a healthy provider sends; null breaks the stream off. */
  finish?: FinishReason;
}

/** Plays `script` on both of the loop's paths and records what it was sent. */
const scriptedBackend = (
  script: ModelMessage[],
  captured: ChatCompletionRequest[],
): BackendAdapter => {
  const next = (req: ChatCompletionRequest) => {
    captured.push(structuredClone(req));
    const { text, calls, finish } = script[captured.length - 1]!;
    return {
      text,
      tool_calls: calls?.map(([name, args], i) => ({
        id: `call_${captured.length}_${i}`,
        type: "function" as const,
        function: { name, arguments: args },
      })),
      finish: finish === undefined ? (calls ? "tool_calls" : "stop") : finish,
    } as const;
  };
  return {
    name: "scripted",
    mode: "completions",
    complete: async (req) => {
      const { text, tool_calls, finish } = next(req);
      return {
        ...completion(),
        choices: [
          {
            index: 0,
            message: { role: "assistant", content: text ?? null, tool_calls },
            finish_reason: finish,
          },
        ],
      };
    },
    stream: async function* (req) {
      const { text, tool_calls, finish } = next(req);
      if (text) yield streamChunk({ content: text });
      for (const [index, call] of (tool_calls ?? []).entries()) {
        const { arguments: args, name } = call.function;
        yield streamChunk({
          tool_calls: [
            { index, id: call.id, type: "function", function: { name } },
          ],
        });
        if (args) {
          yield streamChunk({
            tool_calls: [{ index, function: { arguments: args } }],
          });
        }
      }
      if (finish) yield streamChunk({}, finish);
    },
  };
};

const streamed = async (
  agent: AgentLoop,
  ctx: Parameters<AgentLoop["run"]>[0],
) => {
  const gen = agent.stream(ctx);
  for (;;) {
    const r = await gen.next();
    if (r.done) return r.value;
  }
};

describe.each([
  [
    "run",
    (agent: AgentLoop, ctx: Parameters<AgentLoop["run"]>[0]) => agent.run(ctx),
  ],
  ["stream", streamed],
])("a tool call that cannot run, on %s()", (path, execute) => {
  beforeEach(() => {
    mcpState.calls.length = 0;
    mcpState.args.length = 0;
  });

  const clientTool = {
    type: "function" as const,
    name: "open_map",
    parameters: { type: "object", properties: {} },
  };
  const turn = async (
    script: ModelMessage[],
    request: Partial<CreateResponseRequest> = {},
  ) => {
    const captured: ChatCompletionRequest[] = [];
    const agent = new AgentLoop({ backend: scriptedBackend(script, captured) });
    const result = await execute(agent, {
      request: {
        model: "test-model",
        input: "hi",
        tools: [mcpTool],
        ...request,
      },
      history: [],
    });
    return {
      captured,
      result,
      text: result.items.flatMap((it) =>
        it.type === "message"
          ? it.content.map((c) => "text" in c && c.text)
          : [],
      ),
      calls: result.items.filter((it) => it.type === "mcp_call"),
      open: result.items.filter((it) => it.type === "function_call"),
    };
  };
  /** The last message of a request: what the model was told about its call. */
  const told = (req: ChatCompletionRequest) =>
    req.messages[req.messages.length - 1]!.content as string;

  it("tells the model about a tool that does not exist, and lets it go on", async () => {
    const { captured, result, text, calls, open } = await turn([
      { calls: [["look_up", '{"q":1}']] },
      { calls: [["lookup", '{"q":1}']] },
      { text: "Found it." },
    ]);

    expect(told(captured[1])).toBe(
      'Nothing ran: there is no tool named "look_up". The tools you can call are: lookup.',
    );
    expect(mcpState.calls).toEqual(["lookup"]);
    expect(text).toEqual(["Found it."]);
    expect(result.status).toBeUndefined();
    expect(open).toEqual([]);
    expect(calls).toMatchObject([
      { name: "look_up", server_label: "unknown", output: null },
      { name: "lookup", server_label: "docs", error: null },
    ]);
  });

  it("answers a call made when no tools are offered at all", async () => {
    const { captured, text } = await turn(
      [{ calls: [["lookup", "{}"]] }, { text: "I can't look that up." }],
      { tools: undefined },
    );

    expect(told(captured[1])).toContain("No tools are available right now.");
    expect(text).toEqual(["I can't look that up."]);
  });

  it("still hands the client the calls it declared a function for", async () => {
    const { captured, open, calls } = await turn(
      [{ calls: [["open_map", "{}"]] }],
      { tools: [mcpTool, clientTool] },
    );

    expect(captured).toHaveLength(1);
    expect(open).toMatchObject([{ name: "open_map" }]);
    expect(calls).toEqual([]);
  });

  it("answers its own calls before it returns the client's", async () => {
    const { result, calls, open } = await turn(
      [
        {
          calls: [
            ["open_map", "{}"],
            ["lookup", "{}"],
            ["nope", "{}"],
          ],
        },
      ],
      { tools: [mcpTool, clientTool] },
    );

    expect(calls).toMatchObject([
      { name: "lookup", output: "result-1" },
      { name: "nope", output: null },
    ]);
    expect(open).toMatchObject([{ name: "open_map" }]);
    // Last, so that the client's answer follows it directly in the history.
    expect(result.items[result.items.length - 1]).toBe(open[0]);
  });

  it.each([
    ["broken off", '{"q":"abc', "not valid JSON"],
    ["a list", "[1,2]", "not a JSON object"],
    ["a string", '"abc"', "not a JSON object"],
  ])(
    "does not run a tool whose arguments are %s, and asks for them again",
    async (_what, args, problem) => {
      const { captured, text, calls } = await turn([
        { calls: [["lookup", args]] },
        { calls: [["lookup", '{"q":"abc"}']] },
        { text: "Done." },
      ]);

      expect(mcpState.args).toEqual([{ q: "abc" }]);
      expect(told(captured[1])).toContain(`its arguments are ${problem}`);
      // Hosts that parse the history would refuse the broken text itself.
      const assistant = captured[1].messages.find(
        (m) => m.role === "assistant",
      );
      expect(assistant).toMatchObject({
        tool_calls: [{ function: { name: "lookup", arguments: "{}" } }],
      });
      expect(calls[0]).toMatchObject({ arguments: args, output: null });
      expect(text).toEqual(["Done."]);
    },
  );

  it.each(["", "{}", "null"])(
    "runs a tool without arguments when the model sends %j",
    async (args) => {
      const { captured } = await turn([
        { calls: [["lookup", args]] },
        { text: "Done." },
      ]);

      expect(mcpState.args).toEqual([{}]);
      expect(captured[1].messages).toContainEqual(
        expect.objectContaining({
          tool_calls: [
            expect.objectContaining({
              function: { name: "lookup", arguments: "{}" },
            }),
          ],
        }),
      );
    },
  );

  it("does not take a call the output limit cut off for one without arguments", async () => {
    const { captured, text } = await turn([
      {
        calls: [
          ["lookup", '{"q":1}'],
          ["lookup", ""],
        ],
        finish: "length",
      },
      { text: "Done." },
    ]);

    expect(mcpState.args).toEqual([{ q: 1 }]);
    expect(told(captured[1])).toContain("reached the output limit");
    expect(text).toEqual(["Done."]);
  });

  it("ends the turn when the model keeps running into its output limit", async () => {
    const cutOff: ModelMessage = {
      calls: [["lookup", '{"code":"import']],
      finish: "length",
    };
    const { captured, result, open } = await turn([
      cutOff,
      cutOff,
      { calls: [["lookup", "{}"]] }, // a call that fits starts the count again
      cutOff,
      cutOff,
      cutOff,
      { text: "never asked for" },
    ]);

    expect(captured).toHaveLength(6);
    expect(result.status).toBe("incomplete");
    expect(result.incompleteDetails).toEqual({ reason: "max_output_tokens" });
    expect(open).toEqual([]);
  });

  if (path === "stream") {
    it("does not run a call the stream broke off in", async () => {
      const { captured, text } = await turn([
        { calls: [["lookup", '{"q":']], finish: null },
        { text: "Done." },
      ]);

      expect(mcpState.calls).toEqual([]);
      expect(told(captured[1])).toContain("was cut off before the call");
      expect(text).toEqual(["Done."]);
    });

    it("reports an answer that broke off as incomplete, with what arrived", async () => {
      const { result, text } = await turn([
        { text: "Your total is", finish: null },
      ]);

      expect(text).toEqual(["Your total is"]);
      expect(result.status).toBe("incomplete");
      expect(result.incompleteDetails).toEqual({ reason: "interrupted" });
    });
  }
});
