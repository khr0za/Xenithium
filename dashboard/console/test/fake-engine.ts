// Changed by khr0za.
/**
 * The fake engine: the endpoints of docs/engine-endpoints.md with recorded or synthetic data.
 * A placeholder until blueshift-server has them. To replay a real server, record its stream with
 *   curl -N 'http://SERVER/xenithium/v1/events' > test/recordings/NAME.sse
 * and start the fake with --replay test/recordings/NAME.sse.
 */
import { readFileSync } from 'node:fs';
import type { IncomingMessage, ServerResponse } from 'node:http';
import type {
  ChatChunk,
  EngineAlert,
  EngineConfig,
  EngineState,
  EngineStats,
  EngineStatus,
  EngineTick,
  HistoryPoint,
  RequestRecord,
  SettingValues,
  TraceInfo,
  TraceLevel,
} from '../src/lib/api/types.ts';
import { catalogue, FLASH, machine, models, moreModels, slots } from './fake/data.ts';
import { answerFor, devices, shapeOf, TraceRecord } from './fake/trace.ts';

const read = (name: string) => readFileSync(new URL(`./recordings/${name}`, import.meta.url), 'utf8');
const HISTORY = JSON.parse(read('history.json')) as {
  step_s: number;
  gen_tok_s: number[];
  step_ms_p50: number[];
};
const ANSWER = JSON.parse(read('chat-answer.json')) as { t: string; draft: boolean }[];
/** The question chat-answer.json answers */
const ANSWERED = "Why doesn't a bigger KV pool slow down decode?";

export interface FakeClock {
  now(): number;
}

export interface EngineOptions {
  clock: FakeClock;
  /** Same numbers on every tick, as in the reference screens */
  frozen: boolean;
  /** The engine does not compute its floor yet */
  noFloor: boolean;
  /** No fields beyond AGENTS.md's list */
  minimal: boolean;
  /** The cards' busy counters are not readable (no observation access) */
  noCounters?: boolean;
  replay?: string | undefined;
}

type Send = (event: string, data: unknown) => void;

export function sse(req: IncomingMessage, res: ServerResponse, onOpen: (send: Send) => () => void): void {
  res.writeHead(200, {
    'Content-Type': 'text/event-stream',
    'Cache-Control': 'no-store',
    Connection: 'keep-alive',
    'X-Accel-Buffering': 'no',
  });
  res.write(': hb\n\n');
  const stop = onOpen((event, data) => res.write(`event: ${event}\ndata: ${JSON.stringify(data)}\n\n`));
  const beat = setInterval(() => res.write(': hb\n\n'), 15_000);
  req.on('close', () => {
    clearInterval(beat);
    stop();
  });
}

export function json(
  res: ServerResponse,
  status: number,
  body: unknown,
  headers: Record<string, string> = {},
): void {
  res.writeHead(status, { 'Content-Type': 'application/json', 'Cache-Control': 'no-store', ...headers });
  res.end(status === 204 ? undefined : JSON.stringify(body));
}

function engineError(res: ServerResponse, status: number, code: string, message: string): void {
  json(res, status, { error: { message, type: 'invalid_request_error', param: null, code } });
}

export async function body(req: IncomingMessage): Promise<unknown> {
  const parts: Buffer[] = [];
  for await (const c of req) parts.push(c as Buffer);
  if (parts.length === 0) return {};
  return JSON.parse(Buffer.concat(parts).toString('utf8')) as unknown;
}

/** Recorded ticks from an SSE capture. */
function replayTicks(path: string): EngineTick[] {
  return readFileSync(path, 'utf8')
    .split(/\r?\n\r?\n/)
    .filter((block) => /^event: ?tick$/m.test(block))
    .flatMap((block) => {
      const line = /^data: ?(.*)$/m.exec(block)?.[1];
      return line ? [JSON.parse(line) as EngineTick] : [];
    });
}

export class FakeEngine {
  state: EngineState = 'serving';
  alive = true;
  modelId = FLASH;
  startedAt: number;
  running: SettingValues;
  presetName = 'Balanced';
  exact = false;
  alerts: EngineAlert[] = [];
  idle = false;
  private readonly opts: EngineOptions;
  private readonly subs = new Set<Send>();
  private readonly recorded: EngineTick[];
  private n = 0;
  /** The request trace's ring: traced requests by id */
  private traces = new Map<string, TraceRecord>();

  constructor(opts: EngineOptions, running: SettingValues) {
    this.opts = opts;
    this.running = { ...running };
    this.startedAt = opts.clock.now() - (3 * 3600 + 12 * 60) * 1000;
    this.recorded = opts.replay ? replayTicks(opts.replay) : [];
  }

  private now(): number {
    return this.opts.clock.now();
  }

  setState(state: EngineState, idle = false): void {
    this.state = state;
    this.idle = idle;
    this.broadcast('state', this.stateEvent());
  }

  raise(alert: Omit<EngineAlert, 'schema' | 'active'>): void {
    const a: EngineAlert = { schema: 'xenithium.alert/1', active: true, ...alert };
    this.alerts = [...this.alerts.filter((x) => x.id !== a.id), a];
    this.broadcast('alert', a);
  }

  clear(id: string): void {
    const a = this.alerts.find((x) => x.id === id);
    if (!a) return;
    this.alerts = this.alerts.filter((x) => x.id !== id);
    this.broadcast('alert', { ...a, active: false, t_ms: this.now() });
  }

  /** The event stream: what is true now, then ticks. Ends with '__end' when the process dies. */
  subscribe(intervalMs: number, send: Send): () => void {
    const stop = () => {
      clearInterval(timer);
      this.subs.delete(sub);
    };
    const sub: Send = (event, data) => {
      if (event === '__end') stop();
      send(event, data);
    };
    const timer = setInterval(() => {
      if (this.state === 'serving' || this.state === 'draining') sub('tick', this.tick(intervalMs));
    }, intervalMs);
    this.subs.add(sub);
    sub('state', this.stateEvent());
    for (const a of this.alerts) sub('alert', a);
    sub('tick', this.tick(intervalMs));
    return stop;
  }

  /** Ends every stream, as a stopped process would. */
  kill(): void {
    this.alive = false;
    for (const s of [...this.subs]) s('__end', null);
    // A restart ends every trace where it stands, and the ring goes with the process.
    for (const t of this.traces.values()) if (t.available() < t.steps.length) t.stoppedAtStep = t.available();
    this.traces = new Map();
  }

  private broadcast(event: string, data: unknown): void {
    for (const s of this.subs) s(event, data);
  }

  private stateEvent() {
    return { schema: 'xenithium.state/1', t_ms: this.now(), state: this.state, idle: this.idle };
  }

  /* ---------- numbers ---------- */

  private wobble(amount: number, speed: number): number {
    return this.opts.frozen ? 0 : amount * Math.sin(this.n / speed) + amount * 0.6 * (Math.random() - 0.5);
  }

  private poolTokens(): number {
    const v = Number(this.running.XEN_KV_POOL_TOKENS);
    return Number.isFinite(v) && v > 0 ? v : 524288;
  }

  tick(intervalMs: number): EngineTick {
    this.n++;
    const rec = this.recorded[this.n % Math.max(1, this.recorded.length)];
    if (rec) return { ...rec, t_ms: this.now() };
    const max = Number(this.running.XEN_SLOTS ?? 16);
    const live = slots.slice(0, max).map((s, i) => {
      const grow = this.opts.frozen ? 0 : this.n;
      if (s.state === 'prefill' && s.prefill_total_tokens) {
        const done = this.opts.frozen ? s.tokens : (s.tokens + grow * 900) % s.prefill_total_tokens;
        return { ...s, tokens: done, prefill_tokens: done };
      }
      if (s.state !== 'decode') return s;
      return {
        ...s,
        tokens: s.tokens + ((grow * 100) % 20_000),
        tok_s: Math.round((s.tok_s ?? 0) + this.wobble(9, 5 + i)),
        tokens_per_step: Math.round(((s.tokens_per_step ?? 2) + this.wobble(0.15, 7 + i)) * 10) / 10,
      };
    });
    const used = 319812 + Math.round(this.wobble(6000, 20));
    const p50 = Math.round((11.4 + this.wobble(0.4, 6)) * 10) / 10;
    const base: EngineTick = {
      schema: 'xenithium.tick/1',
      t_ms: this.now(),
      interval_ms: intervalMs,
      step_ms: { p50, p95: p50 + 1.6 },
      decode_floor_ms: this.opts.noFloor ? null : 8.9,
      tokens_per_step: Math.round((2.31 + this.wobble(0.06, 9)) * 100) / 100,
      gen_tok_s: Math.round(1690 + this.wobble(60, 11)),
      prompt_tok_s: 2210,
      prompt_cached_tok_s: 3960,
      loop_s: {
        prefill: (intervalMs / 1000) * 0.18,
        restore: (intervalMs / 1000) * 0.004,
        decode: (intervalMs / 1000) * 0.72,
        idle: (intervalMs / 1000) * 0.096,
      },
      kv: { pool_tokens: this.poolTokens(), used_tokens: used, lent_tokens: 0, parked_tokens: 73392 },
      queue: { running: live.length, waiting: 0, limit: Number(this.running.XEN_QUEUE_LIMIT ?? 64) },
      slots: live,
    };
    if (!this.opts.minimal) return base;
    return {
      ...base,
      kv: { pool_tokens: base.kv.pool_tokens, used_tokens: used, lent_tokens: 0 },
      queue: { running: base.queue.running, waiting: 0 },
      slots: live.map(({ client: _c, prefill_tokens: _p, prefill_total_tokens: _t, ...rest }) => rest),
    };
  }

  history(): HistoryPoint[] {
    const now = this.now();
    const n = HISTORY.gen_tok_s.length;
    return HISTORY.gen_tok_s.map((gen_tok_s, i) => ({
      t_ms: now - (n - 1 - i) * HISTORY.step_s * 1000,
      gen_tok_s,
      step_ms_p50: HISTORY.step_ms_p50[i] ?? null,
      decode_floor_ms: this.opts.noFloor ? null : 8.9,
      running: 9,
      loop_s: { prefill: 1.8, restore: 0.04, decode: 7.2, idle: 0.96 },
    }));
  }

  private requests(): RequestRecord[] {
    const now = this.now();
    const clients = ['agent-runner', 'docs-qa', 'webui'];
    return Array.from({ length: 100 }, (_, i) => {
      const prompt = 1400 + ((i * 389) % 5200);
      const slow = i % 16 === 0;
      return {
        id: `chatcmpl-${(0x9000 + i * 37).toString(16)}`,
        finished_at_ms: now - (100 - i) * 8_000,
        client: clients[i % 3] ?? null,
        prompt_tokens: prompt,
        cached_tokens: Math.round(prompt * 0.64),
        completion_tokens: 60 + ((i * 53) % 700),
        queue_ms: slow ? 120 : 3,
        ttft_ms: slow ? 860 : 220 + ((i * 41) % 420),
        e2e_ms: 2400 + i * 11,
        steps: 80,
        tokens_per_step: 2.3,
        finish: 'stop' as const,
      };
    });
  }

  private status(): EngineStatus {
    const m = models.find((x) => x.id === this.modelId);
    const t = this.tick(500);
    return {
      schema: 'xenithium.status/1',
      state: this.state,
      started_at_ms: this.startedAt,
      uptime_s: Math.round((this.now() - this.startedAt) / 1000),
      version: machine.engine.version,
      commit: machine.engine.commit,
      model: m
        ? { id: m.id, arch: m.arch, weights_id: m.weights_id, max_context_tokens: m.max_context_tokens }
        : null,
      cards: machine.cards
        .slice(0, m?.cards ?? 4)
        .map(({ index, name, pci, vram_gib }) => ({ index, name, pci, vram_gib })),
      tp: m?.cards ?? 4,
      slots: Number(this.running.XEN_SLOTS ?? 16),
      kv: t.kv,
      queue: t.queue,
      settings_file: m?.settings_file ?? '',
      preset: this.presetName,
      exact: this.exact,
      inexact_settings: this.exact ? [] : ['XEN_KV', 'XEN_PREFILL_W4'],
    };
  }

  private config(): EngineConfig {
    const m = models.find((x) => x.id === this.modelId);
    const cat = catalogue(this.modelId);
    return {
      schema: 'xenithium.config/1',
      model: { id: this.modelId, arch: m?.arch ?? '', weights_id: m?.weights_id ?? null },
      settings: cat.settings
        .filter((s) => s.relevant)
        .map((s) => {
          const set = this.running[s.key];
          const value = set ?? s.default;
          return {
            key: s.key,
            value,
            source:
              set !== undefined
                ? ('file' as const)
                : value === 'auto'
                  ? ('auto' as const)
                  : ('default' as const),
            resolved: value === 'auto' ? '1243648' : value,
          };
        }),
    };
  }

  private stats(): EngineStats {
    return {
      schema: 'xenithium.stats/1',
      t_ms: this.now(),
      loop_seconds: { prefill: 2214.8, restore: 41.2, decode: 7903.1, idle: 1412.6 },
      decode_floor_ms: this.opts.noFloor ? null : 8.9,
      spec: {
        ...(this.opts.minimal ? {} : { drafter: 'MTP', depth: Number(this.running.XEN_MTP_DEPTH ?? 3) }),
        positions: [
          { position: 1, drafted: 693301, accepted: 471444 },
          { position: 2, drafted: 693301, accepted: 284253 },
          { position: 3, drafted: 693301, accepted: 152526 },
        ],
      },
      ...(this.opts.minimal ? {} : { prefix_cache: { snapshots: 31, host_gib: 18.4 } }),
    };
  }

  /* ---------- http ---------- */

  /** Handles a path below /engine. */
  async handle(
    req: IncomingMessage,
    res: ServerResponse,
    path: string,
    query: URLSearchParams,
  ): Promise<void> {
    const get = req.method === 'GET' || req.method === 'HEAD';
    const only = (ok: boolean): boolean => {
      if (!ok) engineError(res, 405, 'method_not_allowed', `Method ${req.method ?? ''} is not allowed here.`);
      return ok;
    };
    const traced = /^\/xenithium\/v1\/requests\/([^/]+)\/trace(?:\/steps\/(\d+))?$/.exec(path);
    if (traced) {
      if (only(get))
        this.trace(req, res, decodeURIComponent(traced[1]!), traced[2] ? Number(traced[2]) : null);
      return;
    }
    const card = /^\/v1\/models\/(.+)$/.exec(path);
    if (card) {
      if (!only(get)) return;
      const id = decodeURIComponent(card[1]!);
      const m = [...models, ...moreModels].find((x) => x.id === id);
      if (!m || id !== this.modelId)
        engineError(res, 404, 'model_not_found', `The server does not serve ${id}.`);
      else json(res, 200, { object: 'model', owned_by: 'blueshift', ...shapeOf(m) });
      return;
    }
    switch (path) {
      case '/xenithium/v1/devices':
        if (only(get))
          json(res, 200, {
            schema: 'xenithium.devices/1',
            devices: devices(this.startedAt + 41_000, !this.opts.noCounters),
          });
        return;
      case '/xenithium/v1/status':
        if (only(get)) json(res, 200, this.status());
        return;
      case '/xenithium/v1/config':
        if (only(get)) json(res, 200, this.config());
        return;
      case '/xenithium/v1/stats':
        if (only(get)) json(res, 200, this.stats());
        return;
      case '/xenithium/v1/requests': {
        if (!only(get)) return;
        const since = Number(query.get('since_ms') ?? 0);
        const limit = Math.min(1000, Math.max(1, Number(query.get('limit') ?? 100)));
        const list = this.requests().filter((r) => r.finished_at_ms > since);
        json(res, 200, { schema: 'xenithium.requests/1', requests: list.slice(-limit) });
        return;
      }
      case '/xenithium/v1/events': {
        if (!only(get)) return;
        const interval = Math.min(5000, Math.max(250, Number(query.get('interval_ms') ?? 500)));
        sse(req, res, (send) =>
          this.subscribe(interval, (event, data) => (event === '__end' ? void res.end() : send(event, data))),
        );
        return;
      }
      case '/xenithium/v1/drain': {
        if (!only(req.method === 'POST')) return;
        this.setState('draining');
        json(res, 202, {
          schema: 'xenithium.drain/1',
          state: 'draining',
          running: 9,
          waiting: 0,
          deadline_at_ms: this.now() + 120_000,
        });
        return;
      }
      case '/v1/chat/completions':
        if (only(req.method === 'POST')) await this.chat(req, res);
        return;
      default:
        engineError(res, 404, 'not_found', `${path} is not an endpoint.`);
    }
  }

  /** The request trace: the stream of one traced request, or one of its steps in detail. */
  private trace(req: IncomingMessage, res: ServerResponse, id: string, step: number | null): void {
    const t = this.traces.get(id);
    if (!t) {
      // Other clients' requests are private: their prompts are not the console's to read.
      if (slots.some((s) => s.request_id === id))
        engineError(
          res,
          403,
          'trace_forbidden',
          'Only requests started from this console, or traced with the admin token, can be opened.',
        );
      else
        engineError(
          res,
          404,
          'trace_not_found',
          `No trace of ${id}: it was not traced, or the trace ring needed its room.`,
        );
      return;
    }
    if (step !== null) {
      const d = step <= t.available() ? t.detail(step) : null;
      if (d) json(res, 200, d);
      else engineError(res, 404, 'step_not_found', `Step ${step} of ${id} has not run.`);
      return;
    }
    sse(req, res, (send) => {
      send('request', t.request);
      send('tokens', t.tokens);
      let sent = 0;
      let ended = false;
      const flush = () => {
        const n = t.available();
        while (sent < n) send('step', t.steps[sent++]);
        if (!ended && (t.stoppedAtStep !== null || sent >= t.steps.length)) {
          ended = true;
          clearInterval(timer);
          send('done', t.done());
          res.end();
        }
      };
      const timer = setInterval(flush, Math.max(20, t.pace));
      flush();
      return () => clearInterval(timer);
    });
  }

  private async chat(req: IncomingMessage, res: ServerResponse): Promise<void> {
    if (this.state === 'draining') {
      res.setHeader('Retry-After', '60');
      engineError(res, 503, 'draining', 'The server is draining and takes no new requests.');
      return;
    }
    const b = (await body(req)) as {
      messages?: { content: string }[];
      xenithium?: { trace?: boolean | string };
      chat_template_kwargs?: { enable_thinking?: boolean };
      temperature?: number;
      top_p?: number;
      seed?: number;
      max_tokens?: number;
    };
    const id = `chatcmpl-${Math.random().toString(16).slice(2, 6)}`;
    // The generation trace: the level asked for, capped by XEN_TRACE. true means light.
    const askedRaw = b.xenithium?.trace;
    const asked: TraceLevel | null =
      askedRaw === true || askedRaw === 'light' ? 'light' : askedRaw === 'full' ? 'full' : null;
    const cap = this.running.XEN_TRACE ?? 'light';
    const level: TraceLevel | null =
      asked === null || cap === 'off' ? null : asked === 'full' && cap === 'light' ? 'light' : asked;
    const capped = asked !== null && level !== asked;
    const trace = asked !== null;
    let record: TraceRecord | null = null;
    if (level !== null) {
      const prompt = b.messages?.at(-1)?.content ?? '';
      const model = [...models, ...moreModels].find((m) => m.id === this.modelId) ?? models[0]!;
      record = new TraceRecord({
        id,
        model,
        prompt,
        // The Chat screen's replies are the recording; the Lab's follow the prompt.
        answer: askedRaw === true ? ANSWER : answerFor(prompt, ANSWER, ANSWERED),
        cached: 20,
        level,
        capped,
        temperature: b.temperature ?? 0.7,
        topP: b.top_p ?? 0.95,
        seed: b.seed ?? 41,
        startedAt: this.now(),
        pace: this.opts.frozen ? 15 : 60,
        counters: !this.opts.noCounters,
        streams: 8,
      });
      this.traces.set(id, record);
    }
    res.writeHead(200, {
      'Content-Type': 'text/event-stream',
      'Cache-Control': 'no-store',
      ...(record ? { 'X-Xenithium-Request-Id': id } : {}),
    });
    let open = true;
    res.on('close', () => (open = false));
    const send = (c: unknown) => res.write(`data: ${JSON.stringify(c)}\n\n`);
    const chunk = (
      delta: ChatChunk['choices'][0]['delta'],
      x?: ChatChunk['xenithium'],
      finish: string | null = null,
    ): ChatChunk => ({
      id,
      choices: [{ index: 0, delta, finish_reason: finish }],
      ...(x ? { xenithium: x } : {}),
    });
    const wait = (msWait: number) => new Promise((r) => setTimeout(r, msWait));
    const pace = this.opts.frozen ? 2 : 14;
    await wait(this.opts.frozen ? 20 : 310);
    send(
      chunk(
        { role: 'assistant', content: '' },
        trace ? { trace_level: level ?? 'off', trace_capped: capped } : undefined,
      ),
    );
    let step = 0;
    let i = 0;
    // A request from the Lab: the reply follows its recorded trace, step by step.
    if (record && askedRaw !== true) {
      for (const s of record.steps) {
        if (!open) break;
        const x = (source: TraceInfo['source']): TraceInfo => ({
          step: s.step,
          drafted: s.drafts.length,
          accepted: s.drafts.filter((d) => d.accepted).length,
          source,
          t_ms: s.t_ms,
        });
        const drafted = s.out.filter((o) => o.source === 'draft').map((o) => o.text);
        const own = s.out.filter((o) => o.source === 'model').map((o) => o.text);
        if (drafted.length > 0) send(chunk({ content: drafted.join('') }, x('draft')));
        if (own.length > 0) send(chunk({ content: own.join('') }, x('model')));
        await wait(record.pace);
      }
      i = ANSWER.length;
    }
    // The reply ends at its token limit, as the engine's does ("length").
    const limit = Math.min(ANSWER.length, b.max_tokens ?? ANSWER.length);
    while (i < limit && open) {
      step++;
      // one step: the accepted drafts, then the model's own token
      const drafts: string[] = [];
      while (ANSWER[i]?.draft && drafts.length < 3 && i < limit) drafts.push(ANSWER[i++]!.t);
      const own = ANSWER[i] && !ANSWER[i]!.draft && i < limit ? ANSWER[i++]!.t : null;
      const x = (source: TraceInfo['source']): TraceInfo => ({
        step,
        drafted: 3,
        accepted: drafts.length,
        source,
        logprob: source === 'draft' ? -0.08 : -0.61,
        t_ms: step * 11.4,
      });
      if (drafts.length > 0) send(chunk({ content: drafts.join('') }, level ? x('draft') : undefined));
      if (own !== null) send(chunk({ content: own }, level ? x('model') : undefined));
      await wait(pace);
    }
    if (!open) return;
    send(chunk({}, undefined, i < ANSWER.length ? 'length' : 'stop'));
    const prompt = 620 + (b.messages ?? []).reduce((s, m) => s + Math.ceil(m.content.length / 4), 0);
    send({
      id,
      choices: [],
      usage: {
        prompt_tokens: prompt,
        completion_tokens: 118,
        total_tokens: prompt + 118,
        prompt_tokens_details: { cached_tokens: Math.round(prompt * 0.64) },
      },
    });
    res.write('data: [DONE]\n\n');
    res.end();
    this.broadcast('request', {
      id,
      finished_at_ms: this.now(),
      client: 'chat@local',
      prompt_tokens: prompt,
      cached_tokens: Math.round(prompt * 0.64),
      completion_tokens: 118,
      queue_ms: 3,
      ttft_ms: 310,
      e2e_ms: 906,
      steps: 49,
      tokens_per_step: 2.4,
      finish: 'stop',
    } satisfies RequestRecord);
  }
}
