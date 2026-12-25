import { describe, expect, it } from "vitest";
import type { ChatCompletionChunk } from "../types/completions.js";
import type { ResponseObject } from "../types/responses.js";
import { translateChunkStream, type StreamEvent } from "./stream.js";

type Delta = ChatCompletionChunk["choices"][0]["delta"];
type FinishReason = ChatCompletionChunk["choices"][0]["finish_reason"];

const chunk = (
  delta: Delta,
  finish_reason: FinishReason = null,
  extra: Partial<ChatCompletionChunk> = {},
): ChatCompletionChunk => ({
  id: "chatcmpl-1",
  object: "chat.completion.chunk",
  created: 1,
  model: "m",
  choices: [{ index: 0, delta, finish_reason }],
  ...extra,
});

const translate = async (chunks: ChatCompletionChunk[]) => {
  const gen = translateChunkStream(
    (async function* () {
      yield* chunks;
    })(),
    { model: "m" } as ResponseObject,
  );
  const events: StreamEvent[] = [];
  for (;;) {
    const r = await gen.next();
    if (r.done) return { events, result: r.value };
    events.push(r.value);
  }
};

const SPOKEN = [
  chunk({ role: "assistant", reasoning: "Let me see." }),
  chunk({ content: "Hel" }),
  chunk({ content: "lo" }),
  chunk({
    tool_calls: [
      {
        index: 0,
        id: "call_1",
        type: "function",
        function: { name: "lookup" },
      },
    ],
  }),
  chunk({ tool_calls: [{ index: 0, function: { arguments: '{"q":1}' } }] }),
];

describe("translateChunkStream closing its items", () => {
  it("closes each item once when the provider repeats the finish_reason", async () => {
    // OpenRouter's last chunk carries the usage and says `stop` a second time.
    const usage = { prompt_tokens: 3, completion_tokens: 2, total_tokens: 5 };
    const { events, result } = await translate([
      ...SPOKEN,
      chunk({ content: "" }, "tool_calls"),
      chunk({ content: "" }, "tool_calls", { usage }),
    ]);

    const closing = events
      .map((e) => e.type)
      .filter((type) => type.endsWith(".done"));
    expect(closing).toEqual([
      "response.reasoning_summary_text.done",
      "response.output_item.done",
      "response.output_text.done",
      "response.content_part.done",
      "response.output_item.done",
      "response.function_call_arguments.done",
      "response.output_item.done",
    ]);
    expect(result.finishReason).toBe("tool_calls");
    expect(result.usage).toMatchObject({ total_tokens: 5 });
    expect(result.items).toMatchObject([
      { type: "reasoning", status: "completed" },
      { type: "message", status: "completed", content: [{ text: "Hello" }] },
      { type: "function_call", status: "completed", arguments: '{"q":1}' },
    ]);
  });

  it("keeps what arrived when the stream ends without a finish_reason", async () => {
    const { events, result } = await translate(SPOKEN);

    expect(result.finishReason).toBeNull();
    expect(result.items).toMatchObject([
      { type: "reasoning", status: "incomplete" },
      { type: "message", status: "incomplete", content: [{ text: "Hello" }] },
      { type: "function_call", status: "incomplete", arguments: '{"q":1}' },
    ]);
    expect(
      events.filter((e) => e.type === "response.output_item.done"),
    ).toHaveLength(3);
  });
});
