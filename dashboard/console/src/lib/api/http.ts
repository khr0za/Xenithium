// Changed by khr0za.
/** fetch for both clients: one origin, JSON, and errors in the interface's voice. */

export class ApiError extends Error {
  readonly status: number;
  readonly code: string;
  readonly details: string | null;

  constructor(status: number, code: string, message: string, details: string | null = null) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
    this.code = code;
    this.details = details;
  }
}

/** Called on every 401, so the shell can show its sign-in screen. */
let unauthorized: () => void = () => {};

export function onUnauthorized(fn: () => void): void {
  unauthorized = fn;
}

export async function toError(res: Response): Promise<ApiError> {
  let code = `http_${res.status}`;
  let message = `The console answered ${res.status}. Open the log for the cause.`;
  let details: string | null = null;
  try {
    const body = (await res.json()) as {
      error?: { code?: string; message?: string; details?: string | null };
    };
    if (body.error?.code) code = body.error.code;
    if (body.error?.message) message = body.error.message;
    details = body.error?.details ?? null;
  } catch {
    // not JSON: the status has to do
  }
  if (res.status === 401) unauthorized();
  return new ApiError(res.status, code, message, details);
}

export async function send(path: string, init: RequestInit = {}): Promise<Response> {
  let res: Response;
  try {
    res = await fetch(path, {
      ...init,
      headers: {
        ...(init.body !== undefined ? { 'Content-Type': 'application/json' } : {}),
        // Other origins cannot send this without CORS, which the backend never grants.
        'X-Xenithium-Console': '1',
        ...init.headers,
      },
    });
  } catch (e) {
    if (e instanceof DOMException && e.name === 'AbortError') throw e;
    throw new ApiError(
      0,
      'unreachable',
      'The console did not answer. Check that blueshift-launch is running.',
    );
  }
  if (!res.ok) throw await toError(res);
  return res;
}

export async function request<T>(
  method: string,
  path: string,
  body?: unknown,
  signal?: AbortSignal,
): Promise<T> {
  const res = await send(path, {
    method,
    ...(body !== undefined ? { body: JSON.stringify(body) } : {}),
    ...(signal ? { signal } : {}),
  });
  if (res.status === 204) return undefined as T;
  return (await res.json()) as T;
}

/** The words to show for anything thrown. */
export function errorText(e: unknown): string {
  return e instanceof Error ? e.message : String(e);
}

export function isAbort(e: unknown): boolean {
  return e instanceof DOMException && e.name === 'AbortError';
}
