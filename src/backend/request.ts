import type {
  ChatCompletionChunk,
  ChatCompletionError,
} from "../types/completions.js";
import {
  describeErrorBody,
  discardBody,
  isRetryableFetchError,
  isRetryableResponse,
  retryDelayMs,
  sleep,
} from "../util/http.js";
import { parseSSE } from "./sse.js";

const DEFAULT_MAX_RETRIES = 2;

/** Retry settings shared by every adapter that talks HTTP. */
export interface RetryOptions {
  /**
   * How many times a request that failed transiently is sent again. Default
   * 2, so up to three attempts, like OpenAI's own SDK; `0` disables retries.
   *
   * Transient means a dropped connection, 408/409/429 or any 5xx. A failure
   * the provider reports inside a `200` counts the same: OpenRouter commits
   * the status as soon as a host accepts the request, so a host that fails
   * before its first token can only say so in the body. Once part of a
   * streamed answer has been handed over it is never asked for again — the
   * caller would receive its beginning twice — and the failure is thrown.
   *
   * The wait before each retry follows the server's `retry-after` hint when
   * it gives one, otherwise 0.5 s doubling to 8 s. Aborting the request's
   * signal stops the retries at once.
   */
  maxRetries?: number;
}

/** The retry count an adapter runs with. Throws on one it cannot honor. */
export function resolveMaxRetries(
  adapter: string,
  maxRetries?: number,
): number {
  const resolved = maxRetries ?? DEFAULT_MAX_RETRIES;
  if (!Number.isInteger(resolved) || resolved < 0) {
    throw new Error(
      `${adapter}: \`maxRetries\` must be a non-negative integer, got ${String(maxRetries)}`,
    );
  }
  return resolved;
}

/**
 * A request the provider refused or could not finish. `status` is the HTTP
 * status, or the one the provider named when it reported the failure inside a
 * `200`. `body` keeps the raw text.
 */
export class BackendError extends Error {
  /** Attempts made before giving up, counting the first. */
  readonly attempts: number;

  constructor(
    public status: number,
    public body: string,
    attempts = 1,
  ) {
    // A gateway's HTML error page is reduced to its title; the raw text
    // stays on `body`.
    super(
      `Backend error ${status}: ${describeErrorBody(body, 500)}${attempts > 1 ? ` [${attempts} attempts]` : ""}`,
    );
    this.name = "BackendError";
    this.attempts = attempts;
  }
}

interface BackendRequest<T> {
  fetch: typeof fetch;
  url: string;
  /** Headers and body. Sent as they are on every attempt. */
  init: RequestInit;
  maxRetries: number;
  signal?: AbortSignal;
  /**
   * Takes what the caller needs out of a `200` answer. What it throws is a
   * failure of the request like any other, and retried on the same terms.
   */
  read: (res: Response) => Promise<T>;
}

/** Sends one POST to a provider, again when it fails transiently. */
export async function request<T>(req: BackendRequest<T>): Promise<T> {
  const { fetch, url, init, maxRetries, signal, read } = req;
  for (let attempt = 1; ; attempt++) {
    let res: Response | undefined;
    try {
      res = await fetch(url, { ...init, method: "POST", signal });
      if (!res.ok) {
        const body = await res.text().catch(() => "(no body)");
        throw new BackendError(res.status, body);
      }
      return await read(res);
    } catch (err) {
      if (attempt > maxRetries || !isTransient(err, res, signal)) {
        throw err instanceof BackendError
          ? new BackendError(err.status, err.body, attempt)
          : err;
      }
      if (res) await discardBody(res);
      await sleep(retryDelayMs(attempt - 1, res), signal);
    }
  }
}

function isTransient(
  err: unknown,
  res: Response | undefined,
  signal: AbortSignal | undefined,
): boolean {
  if (err instanceof BackendError) {
    const headers = res?.headers ?? new Headers();
    return (
      !signal?.aborted &&
      isRetryableResponse({ status: err.status, headers }, true)
    );
  }
  // A `200` whose body is not JSON came from something that is not the API.
  if (err instanceof SyntaxError) return false;
  return isRetryableFetchError(err, signal, true);
}

/** Reads a JSON answer, throwing the failure it reports, if any. */
export async function readAnswer<T>(res: Response): Promise<T> {
  return unwrapAnswer((await res.json()) as T);
}

/**
 * Opens a chat-completions event stream and reads it up to the first chunk
 * that carries output. Until then nothing has reached the caller, so a
 * failure is thrown from here, where `request` can still try again. After it,
 * a failure ends the stream the caller is reading.
 */
export async function openChunkStream(
  res: Response,
): Promise<AsyncGenerator<ChatCompletionChunk>> {
  if (!res.body) throw new BackendError(res.status, "(no body)");
  const chunks = parseSSE<ChatCompletionChunk>(res.body);
  const held: ChatCompletionChunk[] = [];
  try {
    do {
      const next = await chunks.next();
      if (next.done) {
        throw new BackendError(
          502,
          "The stream ended before the model answered.",
        );
      }
      held.push(unwrapAnswer(next.value));
    } while (!carriesOutput(held[held.length - 1]!));
  } catch (err) {
    // Lets go of the body, so that `request` can discard it.
    await chunks.return(undefined);
    throw err;
  }
  return (async function* () {
    try {
      yield* held;
      for await (const chunk of chunks) yield unwrapAnswer(chunk);
    } finally {
      await chunks.return(undefined);
    }
  })();
}

/** Whether a chunk says anything beyond "the assistant is about to speak". */
function carriesOutput(chunk: ChatCompletionChunk): boolean {
  const choice = chunk.choices?.[0];
  if (!choice) return false;
  if (choice.finish_reason) return true;
  const { role: _role, ...delta } = choice.delta ?? {};
  return Object.values(delta).some((value) =>
    Array.isArray(value) ? value.length > 0 : Boolean(value),
  );
}

/**
 * The payload of a `200` answer, or — thrown — the failure it reports.
 * OpenRouter puts one on the payload itself, or on the choice next to the
 * partial content, with `finish_reason: "error"`.
 */
function unwrapAnswer<T>(payload: T): T {
  const answer = payload as {
    error?: ChatCompletionError | null;
    choices?: Array<{
      error?: ChatCompletionError | null;
      finish_reason?: string | null;
    }>;
  } | null;
  const choice = answer?.choices?.[0];
  const error = answer?.error ?? choice?.error;
  if (!error && choice?.finish_reason !== "error") return payload;
  const code = Number(error?.code);
  throw new BackendError(
    code >= 400 && code < 600 ? code : 502,
    JSON.stringify({
      error: error ?? {
        message: "The provider ended the answer with an error.",
      },
    }),
  );
}
