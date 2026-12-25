import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type {
  ChatCompletionChunk,
  ChatCompletionRequest,
  ChatCompletionResponse,
} from "../types/completions.js";
import { createBackendForSource } from "./from-source.js";
import { OllamaAdapter } from "./ollama.js";
import { OpenRouterAdapter } from "./open-router-compat.js";
import { OpenAICompatAdapter } from "./openai-compat.js";
import { BackendError } from "./request.js";

/** What the fake server does with one request. */
type Step =
  | { status: number; body?: unknown; headers?: Record<string, string> }
  /** A `200` event stream of these payloads. */
  | { events: unknown[]; breakOff?: boolean }
  | { reject: unknown };

/** A fetch that plays `steps` in order, one per request. */
const scripted = (steps: Step[], sent: RequestInit[] = []): typeof fetch =>
  (async (_url: unknown, init: RequestInit) => {
    sent.push(init);
    const step = steps.shift();
    if (!step) throw new Error(`unexpected request #${sent.length}`);
    if ("reject" in step) throw step.reject;
    if ("events" in step) {
      const encoder = new TextEncoder();
      const lines = [
        ...step.events.map((e) => `data: ${JSON.stringify(e)}\n\n`),
        ...(step.breakOff ? [] : ["data: [DONE]\n\n"]),
      ];
      return new Response(
        new ReadableStream({
          pull(controller) {
            const line = lines.shift();
            if (line) controller.enqueue(encoder.encode(line));
            else if (step.breakOff)
              controller.error(networkError("terminated"));
            else controller.close();
          },
        }),
      );
    }
    const body =
      typeof step.body === "string" ? step.body : JSON.stringify(step.body);
    return new Response(body, { status: step.status, headers: step.headers });
  }) as unknown as typeof fetch;

/** undici's rejection for a lost connection. */
const networkError = (message: string) =>
  new TypeError(message, { cause: new Error("other side closed") });

const answer = (content = "ok"): ChatCompletionResponse => ({
  id: "chatcmpl-1",
  object: "chat.completion",
  created: 1,
  model: "m",
  choices: [
    {
      index: 0,
      message: { role: "assistant", content },
      finish_reason: "stop",
    },
  ],
});

const chunk = (
  delta: ChatCompletionChunk["choices"][0]["delta"],
  finish_reason: ChatCompletionChunk["choices"][0]["finish_reason"] = null,
): ChatCompletionChunk => ({
  id: "chatcmpl-1",
  object: "chat.completion.chunk",
  created: 1,
  model: "m",
  choices: [{ index: 0, delta, finish_reason }],
});

/** OpenRouter's error event, as documented for a host that fails in a `200`. */
const errorChunk = (code: number, message = "Provider returned error") => ({
  ...chunk({ content: "" }),
  error: { code, message },
  choices: [{ index: 0, delta: { content: "" }, finish_reason: "error" }],
});

const REQUEST: ChatCompletionRequest = {
  model: "m",
  messages: [{ role: "user", content: "hi" }],
};

const openRouter = (steps: Step[], sent?: RequestInit[], maxRetries?: number) =>
  new OpenRouterAdapter({
    apiKey: "k",
    fetch: scripted(steps, sent),
    maxRetries,
  });

beforeEach(() => {
  vi.useFakeTimers();
});
afterEach(() => {
  vi.useRealTimers();
});

/** Settles a call while the fake clock runs every wait between attempts. */
const settle = async <T>(promise: Promise<T>): Promise<T> => {
  const outcome = promise.then(
    (value) => ({ value }),
    (error: unknown) => ({ error }),
  );
  await vi.runAllTimersAsync();
  const result = await outcome;
  if ("error" in result) throw result.error;
  return result.value;
};

const failure = async (promise: Promise<unknown>): Promise<BackendError> => {
  try {
    await settle(promise);
  } catch (err) {
    return err as BackendError;
  }
  throw new Error("expected the call to fail");
};

/** Reads a stream to its end, or to the error that ends it. */
const read = async (stream: AsyncIterable<ChatCompletionChunk>) => {
  let text = "";
  let error: unknown;
  try {
    for await (const c of stream) text += c.choices[0]?.delta.content ?? "";
  } catch (err) {
    error = err;
  }
  return { text, error };
};

describe("a request that fails before the model answers", () => {
  const ollamaAnswer = {
    model: "m",
    message: { role: "assistant", content: "ok" },
    done: true,
  };
  it.each([
    [
      "OpenRouterAdapter",
      (fetch: typeof globalThis.fetch) =>
        new OpenRouterAdapter({ apiKey: "k", fetch }),
      answer(),
    ],
    [
      "OpenAICompatAdapter",
      (fetch: typeof globalThis.fetch) =>
        new OpenAICompatAdapter({ baseUrl: "http://v/v1", fetch }),
      answer(),
    ],
    [
      "OllamaAdapter",
      (fetch: typeof globalThis.fetch) => new OllamaAdapter({ fetch }),
      ollamaAnswer,
    ],
  ])("is sent again by %s", async (_name, adapter, body) => {
    for (const status of [408, 429, 500, 502, 503, 504]) {
      const sent: RequestInit[] = [];
      const fetch = scripted(
        [
          { status, body: "busy" },
          { status: 200, body },
        ],
        sent,
      );

      const resp = await settle(adapter(fetch).complete(REQUEST));

      expect(resp.choices[0].message.content).toBe("ok");
      expect(sent).toHaveLength(2);
      expect(sent[1].body).toBe(sent[0].body);
    }
  });

  it("gives up after two retries and says how many attempts were made", async () => {
    const sent: RequestInit[] = [];
    const busy = { status: 503, body: { error: { message: "no capacity" } } };

    const err = await failure(
      openRouter([busy, busy, busy, busy], sent).complete(REQUEST),
    );

    expect(sent).toHaveLength(3);
    expect(err).toBeInstanceOf(BackendError);
    expect(err).toMatchObject({ status: 503, attempts: 3 });
    expect(err.body).toBe(JSON.stringify(busy.body));
    expect(err.message).toBe(
      'Backend error 503: {"error":{"message":"no capacity"}} [3 attempts]',
    );
  });

  it.each([400, 401, 402, 403, 404, 422])(
    "is not sent again on a %s, which would only fail again",
    async (status) => {
      const sent: RequestInit[] = [];

      const err = await failure(
        openRouter([{ status, body: "no" }], sent).complete(REQUEST),
      );

      expect(sent).toHaveLength(1);
      expect(err.message).toBe(`Backend error ${status}: no`);
    },
  );

  it("follows the server's own word on whether to retry", async () => {
    const sent: RequestInit[] = [];
    const headers = { "x-should-retry": "false" };

    await failure(
      openRouter([{ status: 429, headers }], sent).complete(REQUEST),
    );

    expect(sent).toHaveLength(1);
  });

  it("is sent again when the connection drops", async () => {
    const sent: RequestInit[] = [];
    const adapter = openRouter(
      [
        { reject: networkError("fetch failed") },
        { status: 200, body: answer() },
      ],
      sent,
    );

    await expect(settle(adapter.complete(REQUEST))).resolves.toMatchObject({
      object: "chat.completion",
    });
    expect(sent).toHaveLength(2);
  });

  it("is left alone once the caller has aborted, also between attempts", async () => {
    const sent: RequestInit[] = [];
    const abort = new AbortController();
    const call = openRouter([{ status: 503 }], sent).complete(
      REQUEST,
      abort.signal,
    );
    const outcome = call.catch((err: unknown) => err);
    await vi.advanceTimersByTimeAsync(100); // inside the first wait
    abort.abort(new Error("user left"));

    await expect(outcome).resolves.toMatchObject({ message: "user left" });
    expect(sent).toHaveLength(1);
  });

  it("takes maxRetries from the source's config, and refuses a bad one", async () => {
    const sent: RequestInit[] = [];
    const adapter = createBackendForSource("openRouter", {
      apiKey: "k",
      maxRetries: 0,
      fetch: scripted([{ status: 503 }], sent),
    });

    await failure(adapter.complete!(REQUEST));

    expect(sent).toHaveLength(1);
    for (const maxRetries of [-1, 1.5, Number.NaN]) {
      expect(() => openRouter([], [], maxRetries)).toThrow(
        "OpenRouterAdapter: `maxRetries` must be a non-negative integer",
      );
    }
  });

  it("is retried on the native /responses endpoint and for embeddings too", async () => {
    const sent: RequestInit[] = [];
    const busy = { status: 502, body: "bad gateway" };
    const adapter = new OpenAICompatAdapter({
      baseUrl: "https://api.openai.com/v1",
      endpoint: "responses",
      fetch: scripted(
        [
          busy,
          { status: 200, body: { id: "resp_1" } },
          busy,
          { events: [{ type: "response.completed" }] },
          busy,
          { status: 200, body: { object: "list", data: [] } },
        ],
        sent,
      ),
    });

    await expect(
      settle(adapter.respond({ model: "m", input: "hi" })),
    ).resolves.toEqual({ id: "resp_1" });
    const streamed = adapter.respondStream({ model: "m", input: "hi" });
    await expect(settle(streamed.next())).resolves.toMatchObject({
      value: { type: "response.completed" },
    });
    await expect(
      settle(adapter.embeddings({ model: "m", input: "hi" })),
    ).resolves.toEqual({ object: "list", data: [] });
    expect(sent).toHaveLength(6);
  });

  it("sends an audio upload again in full", async () => {
    const sent: RequestInit[] = [];
    const adapter = new OpenAICompatAdapter({
      baseUrl: "https://api.openai.com/v1",
      fetch: scripted(
        [{ status: 503 }, { status: 200, body: { text: "hi" } }],
        sent,
      ),
    });

    const result = await settle(
      adapter.transcribe({
        model: "whisper",
        file: new Uint8Array([1, 2, 3]),
        filename: "a.mp3",
      }),
    );

    expect(result.text).toBe("hi");
    const file = (sent[1].body as FormData).get("file") as File;
    expect(file.size).toBe(3);
  });
});

describe("a failure the provider reports inside a 200", () => {
  it.each([
    [
      "on the body",
      { error: { code: 502, message: "Provider returned error" } },
    ],
    [
      "next to partial content",
      {
        choices: [
          {
            index: 0,
            message: { role: "assistant", content: "Your total is" },
            finish_reason: "error",
            error: { code: 502, message: "Provider disconnected" },
          },
        ],
      },
    ],
  ])("is retried like a status, when it is %s", async (_where, body) => {
    const sent: RequestInit[] = [];
    const adapter = openRouter(
      [
        { status: 200, body },
        { status: 200, body: answer("Your total is 5") },
      ],
      sent,
    );

    const resp = await settle(adapter.complete(REQUEST));

    expect(resp.choices[0].message.content).toBe("Your total is 5");
    expect(sent).toHaveLength(2);
  });

  it("is thrown with its own status when it would only happen again", async () => {
    const sent: RequestInit[] = [];
    const error = { code: 400, message: "context length exceeded" };

    const err = await failure(
      openRouter([{ status: 200, body: { error } }], sent).complete(REQUEST),
    );

    expect(sent).toHaveLength(1);
    expect(err.status).toBe(400);
    expect(err.message).toContain("context length exceeded");
  });

  it("counts as a 502 when it names no status", async () => {
    const body = { error: { code: "model_crashed", message: "oops" } };

    const err = await failure(
      openRouter([{ status: 200, body }], [], 0).complete(REQUEST),
    );

    expect(err.status).toBe(502);
  });

  it("does not mistake a page that is not JSON for a dropped connection", async () => {
    const sent: RequestInit[] = [];

    const err = await failure(
      openRouter([{ status: 200, body: "<html>login</html>" }], sent).complete(
        REQUEST,
      ),
    );

    expect(err).toBeInstanceOf(SyntaxError);
    expect(sent).toHaveLength(1);
  });
});

describe("a stream that fails", () => {
  const whole = {
    events: [
      chunk({ content: "Hello " }),
      chunk({ content: "there" }),
      chunk({}, "stop"),
    ],
  };

  it("is started again when nothing has been shown yet", async () => {
    const sent: RequestInit[] = [];
    const starts: Step[] = [
      { status: 429 },
      { events: [errorChunk(503)] },
      // Announces an answer, then has none.
      { events: [chunk({ role: "assistant", content: "" }), errorChunk(502)] },
      { events: [chunk({ role: "assistant", content: "" })], breakOff: true },
      { events: [] },
    ];
    for (const start of starts) {
      const { text, error } = await settle(
        read(
          openRouter([start, { events: [...whole.events] }], sent).stream(
            REQUEST,
          ),
        ),
      );
      expect(error).toBeUndefined();
      expect(text).toBe("Hello there");
    }
    expect(sent).toHaveLength(starts.length * 2);
  });

  it("is never started again once part of the answer was handed over", async () => {
    for (const [ending, message] of [
      [{ events: [errorChunk(502)] }, "Backend error 502"],
      [{ events: [], breakOff: true }, "terminated"],
    ] as const) {
      const sent: RequestInit[] = [];
      const events = [chunk({ content: "Your total" }), ...ending.events];

      const { text, error } = await settle(
        read(openRouter([{ ...ending, events }], sent).stream(REQUEST)),
      );

      expect(text).toBe("Your total");
      expect(String(error)).toContain(message);
      expect(sent).toHaveLength(1);
    }
  });

  it("hands over every chunk of a healthy stream, the opening one included", async () => {
    const events = [chunk({ role: "assistant", content: "" }), ...whole.events];
    const received: ChatCompletionChunk[] = [];

    for await (const c of openRouter([{ events }]).stream(REQUEST)) {
      received.push(c);
    }

    expect(received).toEqual(events);
  });

  it("fails the call when every attempt ends without an answer", async () => {
    const empty = { events: [] };

    const { error } = await settle(
      read(openRouter([empty, empty, empty]).stream(REQUEST)),
    );

    expect(error).toMatchObject({ status: 502, attempts: 3 });
  });
});
