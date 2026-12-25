import type {
  ChatCompletionChunk,
  ChatCompletionRequest,
  ChatCompletionResponse,
} from "../types/completions.js";
import type {
  TranscriptionRequest,
  TranscriptionResponse,
} from "../types/audio.js";
import type {
  EmbeddingsRequest,
  EmbeddingsResponse,
} from "../types/embeddings.js";
import type {
  CreateResponseRequest,
  ResponseObject,
} from "../types/responses.js";
import type { StreamEvent } from "../translate/stream.js";
import type { BackendAdapter } from "./adapter.js";
import {
  BackendError,
  openChunkStream,
  readAnswer,
  request,
  resolveMaxRetries,
  type RetryOptions,
} from "./request.js";
import { parseSSE } from "./sse.js";
import {
  audioBlob,
  describeAudio,
  normalizeTranscription,
} from "./transcription.js";

export interface OpenAICompatAdapterOptions extends RetryOptions {
  /** Base URL without trailing endpoint, e.g. "https://api.openai.com/v1". */
  baseUrl: string;
  apiKey?: string;
  headers?: Record<string, string>;
  fetch?: typeof fetch;
  /** Optional model override: force all requests to use this model regardless of client input. */
  forceModel?: string;
  /**
   * Which upstream endpoint to call:
   *  - `"completions"` (default) → `POST {baseUrl}/chat/completions`
   *  - `"responses"`             → `POST {baseUrl}/responses`
   */
  endpoint?: "completions" | "responses";
  /**
   * Which token-limit key to send on chat-completions requests.
   * api.openai.com rejects `max_tokens` for reasoning models (o-series,
   * gpt-5*) and wants `max_completion_tokens`; most OSS servers only know
   * `max_tokens`. Default `"max_tokens"`.
   */
  maxTokensParam?: "max_tokens" | "max_completion_tokens";
}

/**
 * Talks to any server implementing either of OpenAI's HTTP surfaces:
 *
 * - `endpoint: "completions"` (default) — `POST /chat/completions` with the
 *   OpenAI Chat-Completions JSON schema. Covers OpenAI, Ollama's
 *   `/v1/chat/completions`, vLLM, llama.cpp server, TGI with openai-adapter,
 *   LiteLLM, Together, Groq.
 *
 * - `endpoint: "responses"` — `POST /responses` with the OpenAI
 *   Responses-API schema. Pass-through with no translation.
 */
export class OpenAICompatAdapter implements BackendAdapter {
  readonly name = "openai-compat";
  readonly mode: "completions" | "responses";
  private baseUrl: string;
  private fetch: typeof fetch;
  private maxRetries: number;

  constructor(private opts: OpenAICompatAdapterOptions) {
    this.baseUrl = opts.baseUrl.replace(/\/+$/, "");
    this.fetch = opts.fetch ?? fetch;
    this.mode = opts.endpoint ?? "completions";
    this.maxRetries = resolveMaxRetries("OpenAICompatAdapter", opts.maxRetries);
  }

  private headers(extra?: Record<string, string>) {
    const h: Record<string, string> = {
      "content-type": "application/json",
      ...(this.opts.headers ?? {}),
      ...(extra ?? {}),
    };
    if (this.opts.apiKey) h["authorization"] = `Bearer ${this.opts.apiKey}`;
    return h;
  }

  /**
   * Headers for a multipart body: no content-type, so `fetch` sets the
   * multipart boundary itself — a configured JSON content-type would hide it
   * and the server could not parse the upload.
   */
  private multipartHeaders() {
    const h: Record<string, string> = {};
    for (const [key, value] of Object.entries(this.opts.headers ?? {})) {
      if (key.toLowerCase() !== "content-type") h[key] = value;
    }
    if (this.opts.apiKey) h["authorization"] = `Bearer ${this.opts.apiKey}`;
    return h;
  }

  private prepare<T extends { model: string }>(req: T): T {
    let out: T = this.opts.forceModel
      ? { ...req, model: this.opts.forceModel }
      : req;
    const maxTokens = (out as { max_tokens?: number }).max_tokens;
    if (
      this.opts.maxTokensParam === "max_completion_tokens" &&
      maxTokens !== undefined
    ) {
      const { max_tokens: _max_tokens, ...rest } = out as T & {
        max_tokens?: number;
      };
      out = { ...rest, max_completion_tokens: maxTokens } as unknown as T;
    }
    return out;
  }

  private post<T>(
    path: string,
    init: RequestInit,
    signal: AbortSignal | undefined,
    read: (res: Response) => Promise<T>,
  ): Promise<T> {
    return request({
      fetch: this.fetch,
      url: `${this.baseUrl}${path}`,
      init,
      maxRetries: this.maxRetries,
      signal,
      read,
    });
  }

  // ---- chat-completions endpoint ------------------------------------------
  async complete(
    req: ChatCompletionRequest,
    signal?: AbortSignal,
  ): Promise<ChatCompletionResponse> {
    assertNoUrlFileData(req);
    return this.post(
      "/chat/completions",
      {
        headers: this.headers(),
        body: JSON.stringify({ ...this.prepare(req), stream: false }),
      },
      signal,
      readAnswer<ChatCompletionResponse>,
    );
  }

  async *stream(
    req: ChatCompletionRequest,
    signal?: AbortSignal,
  ): AsyncGenerator<ChatCompletionChunk> {
    assertNoUrlFileData(req);
    yield* await this.post(
      "/chat/completions",
      {
        headers: this.headers({ accept: "text/event-stream" }),
        body: JSON.stringify({
          ...this.prepare(req),
          stream: true,
          stream_options: {
            include_usage: true,
            ...(req.stream_options ?? {}),
          },
        }),
      },
      signal,
      openChunkStream,
    );
  }

  // ---- responses endpoint -------------------------------------------------
  async respond(
    req: CreateResponseRequest,
    signal?: AbortSignal,
  ): Promise<ResponseObject> {
    return this.post(
      "/responses",
      {
        headers: this.headers(),
        body: JSON.stringify({ ...this.prepare(req), stream: false }),
      },
      signal,
      async (res) => (await res.json()) as ResponseObject,
    );
  }

  async *respondStream(
    req: CreateResponseRequest,
    signal?: AbortSignal,
  ): AsyncGenerator<StreamEvent> {
    yield* await this.post(
      "/responses",
      {
        headers: this.headers({ accept: "text/event-stream" }),
        body: JSON.stringify({ ...this.prepare(req), stream: true }),
      },
      signal,
      async (res) => {
        if (!res.body) throw new BackendError(res.status, "(no body)");
        return parseSSE<StreamEvent>(res.body);
      },
    );
  }

  async embeddings(
    req: EmbeddingsRequest,
    signal?: AbortSignal,
  ): Promise<EmbeddingsResponse> {
    return this.post(
      "/embeddings",
      { headers: this.headers(), body: JSON.stringify(this.prepare(req)) },
      signal,
      readAnswer<EmbeddingsResponse>,
    );
  }

  /**
   * `POST {baseUrl}/audio/transcriptions` as multipart form data — the shape
   * OpenAI and the OpenAI-compatible servers (Groq, vLLM, LocalAI, …) take.
   * `languages` goes out as `languages[]` (OpenAI's `gpt-transcribe`) and
   * replaces `language`, which the API rejects alongside it. `forceModel` is
   * not applied: it names a chat model.
   */
  async transcribe(
    req: TranscriptionRequest,
    signal?: AbortSignal,
  ): Promise<TranscriptionResponse> {
    const audio = describeAudio(req);
    const form = new FormData();
    form.append("file", await audioBlob(req, audio.mime), audio.filename);
    form.append("model", req.model);
    if (req.languages?.length) {
      for (const language of req.languages) {
        form.append("languages[]", language);
      }
    } else if (req.language) {
      form.append("language", req.language);
    }
    if (req.prompt) form.append("prompt", req.prompt);
    for (const keyword of req.keywords ?? []) {
      form.append("keywords[]", keyword);
    }
    if (req.temperature !== undefined) {
      form.append("temperature", String(req.temperature));
    }
    if (req.response_format) {
      form.append("response_format", req.response_format);
    }
    return this.post(
      "/audio/transcriptions",
      { headers: this.multipartHeaders(), body: form },
      signal,
      async (res) =>
        normalizeTranscription(
          await readAnswer(res),
          req.model,
          res.headers.get("x-request-id"),
        ),
    );
  }
}

/**
 * Chat-completions backends behind this adapter take documents as base64
 * `file_data` or an uploaded `file_id` only — a plain URL in `file_data` is
 * an OpenRouter file-parser extension (the translator maps
 * `input_file.file_url` there for `OpenRouterAdapter` to consume).
 *
 */
function assertNoUrlFileData(req: ChatCompletionRequest): void {
  for (const msg of req.messages) {
    if (!Array.isArray(msg.content)) continue;
    for (const part of msg.content) {
      if (part.type !== "file") continue;
      const data = part.file.file_data;
      if (!data || isBase64Document(data)) continue;
      throw new Error(
        `input_file: this backend takes documents as base64 \`file_data\` or an uploaded \`file_id\`, and "${excerpt(data)}" is neither. Inline the file as base64 \`file_data\` (optionally as a \`data:\` URI), upload it and pass \`file_id\`, or use a backend that accepts URLs — source "openRouter", or OpenAI's Responses endpoint via \`endpoint: "responses"\`.`,
      );
    }
  }
}

/** A `data:` URI, or a bare base64 payload (no scheme, path, or dot). */
function isBase64Document(data: string): boolean {
  return /^data:/i.test(data) || /^[A-Za-z0-9+/=\s]+$/.test(data);
}

/**
 * The rejected value is quoted back so the caller can see what was wrong with
 * it, but `file_data` holds whole encoded documents — a base64url-encoded PDF
 * fails `isBase64Document` and would otherwise put megabytes into
 * `Error.message`, where it gets logged and re-serialized. The head is enough
 * to recognize a URL, a path, or a scheme typo.
 */
function excerpt(data: string): string {
  const LIMIT = 120;
  return data.length <= LIMIT
    ? data
    : `${data.slice(0, LIMIT)}… (${data.length} chars)`;
}
