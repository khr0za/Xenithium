// Changed by khr0za.
/**
 * The fake console backend: /api/* and the /engine/* proxy, in memory.
 * A placeholder until `blueshift-launch --web` exists. Writes nothing to disk.
 */
import type { IncomingMessage, ServerResponse } from 'node:http';
import type {
  Access,
  Activity,
  ApiKey,
  BenchPhaseStep,
  BenchPreset,
  BenchRun,
  BenchSpec,
  BenchStep,
  ConsoleAlert,
  LabExperiment,
  LogLine,
  Model,
  PowerNow,
  Preset,
  SavedSettings,
  ServerInfo,
  ServerKeys,
  ServerState,
  SettingValues,
  StorageItem,
  Tariff,
} from '../src/lib/api/types.ts';
import { badKeyName, badToken, keyHint } from '../src/lib/logic/access.ts';
import {
  cannotRun,
  isScenarioSpec,
  phases,
  readDraft,
  readScenarioDraft,
  toDraft,
  toScenarioDraft,
} from '../src/lib/logic/benchspec.ts';
import { parsePresetFile } from '../src/lib/logic/presets.ts';
import * as settings from '../src/lib/logic/settings.ts';
import {
  benchPresets,
  catalogue,
  corpora,
  estimate,
  experiments,
  FLASH,
  machine,
  models,
  moreModels,
  presets,
  runs,
  savedValues,
  stepsOfSimple,
  suites,
} from './fake/data.ts';
import { fakePlan } from './fake/plan.ts';
import { powerDay, powerDays, powerHour, powerToday } from './fake/power.ts';
import { scenarios } from './fake/scenarios.ts';
import { body, FakeEngine, json, sse, type FakeClock } from './fake-engine.ts';

export type Scenario =
  | 'serving' // live numbers
  | 'reference' // the reference screens' numbers, clock fixed at 15:30
  | 'stopped'
  | 'loading'
  | 'card-timeout'
  | 'no-floor'
  | 'minimal' // an engine without the fields beyond AGENTS.md's list
  | 'empty' // no benchmarks, presets or experiments yet
  | 'over-budget'
  | 'locked' // listens on the network and asks for a console token
  | 'lan-open' // listens on the network without one
  | 'env-token' // the environment decides about the token
  | 'many-models' // 18 models on the shelf
  | 'trace-off' // XEN_TRACE=off
  | 'trace-light' // XEN_TRACE=light: a request that asks for full is capped
  | 'no-counters'; // the cards' busy counters are not readable

type Send = (event: string, data: unknown) => void;

const clone = <T>(x: T): T => structuredClone(x);

export class FakeConsole {
  readonly scenario: Scenario;
  readonly engine: FakeEngine;
  private readonly clock: FakeClock;
  private readonly subs = new Set<Send>();
  private readonly engineStops = new Map<Send, () => void>();
  private readonly frozen: boolean;
  private server: ServerInfo;
  private saved = new Map<string, SavedSettings>();
  private undo = new Map<string, SavedSettings[]>();
  private presets: Record<string, Preset[]>;
  private runs: BenchRun[];
  private experiments: LabExperiment[];
  private benchPresets: Omit<BenchPreset, 'minutes' | 'unestimated' | 'cannot_run' | 'peak_streams'>[] =
    clone(benchPresets);
  private alerts: ConsoleAlert[] = [];
  private activity: Activity[];
  private logs: LogLine[] = [];
  private logId = 0;
  private seq = 900;
  private busy = false;
  private authed: boolean;
  private token: string | null;
  private access: Omit<Access, 'signed_in'>;
  private apiKeys: Omit<ApiKey, 'requests_today' | 'cost_today'>[] = [];
  private requireKey = false;
  private admin: ServerKeys['admin'];
  private tariff: Tariff = {
    price_per_kwh: 0.15,
    currency: 'USD',
    daily_budget: 2,
    off_peak: { enabled: false, price_per_kwh: 0.09, from: '23:00', to: '07:00' },
    include_host: true,
    host_estimate_w: 120,
    method: 'energy',
    token_prices: { input: null, input_cached: null, output: null },
  };
  private timers = new Set<NodeJS.Timeout>();

  private models: Model[];

  constructor(scenario: Scenario, replay?: string) {
    this.scenario = scenario;
    this.models = scenario === 'many-models' ? [...models, ...moreModels] : models;
    this.frozen = scenario === 'reference' || scenario === 'over-budget';
    // Opt-in: no budget until someone sets one. The reference screens have one.
    if (!this.frozen) this.tariff.daily_budget = null;
    const fixed = new Date(2026, 10, 24, 15, 30).getTime();
    this.clock = this.frozen ? { now: () => fixed } : { now: () => Date.now() };
    const now = this.clock.now();
    this.authed = scenario !== 'locked';
    const lan = scenario === 'locked' || scenario === 'lan-open';
    const env = scenario === 'env-token';
    this.token = scenario === 'locked' || env ? 'open-sesame' : null;
    this.access = {
      bind: lan ? '0.0.0.0:8800' : '127.0.0.1:8800',
      loopback_only: !lan,
      auth: this.token === null ? 'off' : 'token',
      source: env ? 'environment' : scenario === 'locked' || lan ? 'file' : 'default',
      can_change: !env,
      cannot_change_reason: env
        ? 'XEN_CONSOLE_TOKEN is exported in the shell the console was started from, and wins over config/console.env and this screen. Unset it and run scripts/console.sh restart to decide here.'
        : null,
      token_file: '~/xenithium-beta/config/console.env',
      changed_at_ms: null,
    };
    if (scenario === 'over-budget') this.tariff.daily_budget = 1.5;
    this.admin = {
      source: env ? 'environment' : 'console',
      can_change: !env,
      cannot_change_reason: env
        ? 'XEN_ADMIN_TOKEN comes from config/console.env (or the environment): the console uses that one. Change it there and run scripts/console.sh restart, or remove it to let the console make its own.'
        : null,
      changed_at_ms: env ? null : now - 9 * 86_400_000,
      restart_needed: false,
    };
    if (scenario !== 'empty' && scenario !== 'minimal')
      this.apiKeys = [
        ['agent-runner', 'xen-7Qf2…', 31, 40_000],
        ['docs-qa', 'xen-Hm0c…', 24, 190_000],
        ['webui', 'xen-tL9s…', 6, 1_500_000],
      ].map(([name, hint, days, ago], i) => ({
        id: `key:${i + 1}`,
        name: String(name),
        hint: String(hint),
        enabled: true,
        created_at_ms: now - Number(days) * 86_400_000,
        last_used_at_ms: now - Number(ago),
      }));

    /** What the trace scenarios change in the running settings, and in the file they came from */
    const tracing: SettingValues =
      scenario === 'trace-off'
        ? { XEN_TRACE: 'off' }
        : scenario === 'trace-light'
          ? { XEN_TRACE: 'light' }
          : {};
    for (const m of this.models)
      this.saved.set(m.id, {
        model_id: m.id,
        file: m.settings_file,
        version: 41,
        saved_at_ms: now - 3 * 3600_000,
        values: { ...clone(savedValues[m.id] ?? {}), ...(m.id === FLASH ? tracing : {}) },
        preset: {
          id: m.id === FLASH ? 'builtin:flash:balanced' : 'builtin:swift:balanced',
          name: 'Balanced',
          applied: null,
        },
      });
    const empty = scenario === 'empty';
    this.presets = clone(presets);
    if (empty)
      for (const k of Object.keys(this.presets))
        this.presets[k] = (this.presets[k] ?? []).filter((p) => p.source === 'builtin');
    this.runs = empty ? [] : clone(runs);
    this.experiments = empty ? [] : clone(experiments);

    this.engine = new FakeEngine(
      {
        clock: this.clock,
        frozen: this.frozen,
        noFloor: scenario === 'no-floor',
        minimal: scenario === 'minimal',
        noCounters: scenario === 'no-counters',
        replay,
      },
      { ...(savedValues[FLASH] ?? {}), ...tracing },
    );
    this.server = {
      state: 'serving',
      model_id: FLASH,
      pid: 4127,
      url: 'http://0.0.0.0:8000',
      started_at_ms: this.engine.startedAt,
      restart_pending: false,
      pending_changes: 0,
      preset: null,
      load: null,
      busy: null,
      error: null,
    };
    const at = (h: number, m: number) => {
      const d = new Date(now);
      const t = new Date(d.getFullYear(), d.getMonth(), d.getDate(), h, m).getTime();
      return t <= now ? t : now - 60_000;
    };
    this.activity = [
      { at_ms: at(15, 22), level: 'warn', text: 'KV pool 94%, 2 requests waited' },
      { at_ms: at(12, 5), level: 'ok', text: 'Restarted with preset Balanced' },
      { at_ms: at(12, 6), level: 'ok', text: 'Warm-up done in 71 s' },
    ];
    this.seedLogs(at);

    if (scenario === 'stopped' || scenario === 'empty') this.stopNow(null);
    if (scenario === 'loading') this.beginLoad(false);
    if (scenario === 'card-timeout') {
      this.stopNow({
        at_ms: now - 40_000,
        message: 'Card 1 did not answer within 1 s. Serving stopped. Replies in flight ended with an error.',
        log_line: '[error] exchange: card 1 (0000:04:00.0) no ack after 1000 ms at layer 17, phase allreduce',
      });
      this.raise({
        id: 'card-timeout',
        level: 'error',
        code: 'card_timeout',
        title: 'Card 1 did not answer within 1 s. Serving stopped.',
        text: 'Replies in flight ended with an error. Restart, open the log, or check the PCIe link of card 1.',
        setting: null,
        at_ms: now - 40_000,
      });
    }
    if (['serving', 'reference', 'minimal', 'no-floor', 'over-budget'].includes(scenario))
      this.engine.raise({
        t_ms: at(15, 22),
        id: 'kv-preempt',
        level: 'warn',
        code: 'kv_preempted',
        text: 'KV pool reached 94%, and 2 requests waited 4 s. Long agent runs filled the pool. Raise the KV pool or lower Max context in Configure. Serving continued.',
        setting: 'XEN_KV_POOL_TOKENS',
      });
    this.every(1000, () => this.broadcast('power', this.powerNow()));
  }

  dispose(): void {
    for (const t of this.timers) {
      clearInterval(t);
      clearTimeout(t);
    }
    this.engine.kill();
    for (const stop of this.engineStops.values()) stop();
    for (const s of [...this.subs]) s('__end', null);
  }

  /* ---------- helpers ---------- */

  private now(): number {
    return this.clock.now();
  }

  private every(period: number, fn: () => void): void {
    this.timers.add(setInterval(fn, period).unref());
  }

  private after(delay: number, fn: () => void): void {
    this.timers.add(setTimeout(fn, delay));
  }

  private broadcast(event: string, data: unknown): void {
    for (const s of this.subs) s(event, data);
  }

  private raise(a: Omit<ConsoleAlert, 'active' | 'source'>): void {
    const alert: ConsoleAlert = { ...a, active: true, source: 'console' };
    this.alerts = [...this.alerts.filter((x) => x.id !== a.id), alert];
    this.broadcast('alert', alert);
  }

  private clearAlert(id: string): void {
    const a = this.alerts.find((x) => x.id === id);
    if (!a) return;
    this.alerts = this.alerts.filter((x) => x.id !== id);
    this.broadcast('alert', { ...a, active: false });
  }

  private note(level: Activity['level'], text: string): void {
    const e: Activity = { at_ms: this.now(), level, text };
    this.activity.unshift(e);
    this.broadcast('activity', e);
    this.log(level === 'ok' || level === 'info' ? level : level, 'console', text);
  }

  private log(level: LogLine['level'], source: LogLine['source'], text: string, at = this.now()): void {
    const line: LogLine = { id: ++this.logId, at_ms: at, level, source, text };
    this.logs.push(line);
    this.broadcast('log', line);
  }

  private seedLogs(at: (h: number, m: number) => number): void {
    const l = (
      h: number,
      m: number,
      level: LogLine['level'],
      text: string,
      source: LogLine['source'] = 'server',
    ) => this.log(level, source, text, at(h, m));
    l(
      12,
      4,
      'info',
      'launch: blueshift-server --model ~/models/qwen38-flash-next --tp 4 --slots 16',
      'console',
    );
    l(12, 4, 'info', 'load: reading 41.2 GB from ~/models/qwen38-flash-next, 12 files');
    l(12, 5, 'info', 'load: weights on 4 cards, 11.2 GiB each');
    l(12, 5, 'info', 'plan: KV pool 524288 tokens, 6.1 GiB per card, int8, 2.0 contexts of 262144');
    l(12, 5, 'ok', 'Restarted with preset Balanced', 'console');
    l(12, 6, 'ok', 'warm-up: done in 71 s, decode floor 8.9 ms');
    l(12, 6, 'info', 'listen: http://0.0.0.0:8000');
    l(13, 40, 'info', 'prefix cache: 31 snapshots, 18.4 GiB of host RAM');
    l(15, 22, 'warn', 'kv: pool 94% (492830 of 524288 tokens), slot 4 paused for recompute');
    l(15, 22, 'warn', 'queue: chatcmpl-5b19 and chatcmpl-0d6f waited 4.1 s for pages');
    l(15, 23, 'info', 'kv: slot 4 resumed, recomputed 61200 tokens in 8.4 s');
  }

  private powerNow(): PowerNow {
    const p = powerToday(this.now(), this.tariff);
    const on = this.server.state !== 'stopped';
    const jitter = this.frozen ? 0 : Math.round((Math.random() - 0.5) * 24);
    const boards = this.frozen ? 535 : on ? Math.round((p.boards_w ?? 0) + jitter) : 118;
    return {
      t_ms: this.now(),
      boards_w: boards,
      host_w: p.host_w,
      host_source: p.host_source,
      cards_w: p.cards.map((c) => c.now_w ?? 0),
      energy_today_kwh: p.energy_kwh,
      method: p.method,
      cost_today: p.cost,
      cost_projected: p.cost_projected,
      energy_cost_today: p.energy_cost,
      energy_cost_projected: p.energy_cost_projected,
      currency: p.currency,
      daily_budget: this.tariff.daily_budget,
      requests_today: p.requests,
    };
  }

  private settingsOf(modelId: string): SavedSettings {
    const s = this.saved.get(modelId);
    if (!s) throw new HttpError(404, 'not_found', `${modelId} is not on this machine.`);
    return s;
  }

  /** The server body, with what differs between the file and the running server. */
  private serverInfo(): ServerInfo {
    const id = this.server.model_id;
    if (!id) return this.server;
    const saved = this.settingsOf(id);
    const cat = catalogue(id);
    const live = !['stopped', 'loading', 'restarting', 'stopping'].includes(this.server.state);
    const pending = live ? settings.changes(cat, this.engine.running, saved.values).length : 0;
    const base = this.presetValues(saved.preset?.id ?? null, id);
    const edits = base && !saved.preset?.applied ? settings.changes(cat, base, saved.values).length : 0;
    return {
      ...this.server,
      restart_pending: pending > 0,
      pending_changes: pending,
      busy: this.busy ? 'benchmark' : null,
      preset: {
        label: settings.presetLabel(saved, edits),
        id: saved.preset?.id ?? null,
        exact: settings.inexact(cat, saved.values).length === 0,
      },
    };
  }

  private presetValues(id: string | null, modelId: string): SettingValues | null {
    const p = id ? (this.presets[modelId] ?? []).find((x) => x.id === id) : undefined;
    return p && p.source !== 'bench' ? p.settings : null;
  }

  private pushServer(): void {
    this.broadcast('server', this.serverInfo());
  }

  private setServer(state: ServerState, over: Partial<ServerInfo> = {}): void {
    this.server = { ...this.server, state, ...over };
    this.pushServer();
  }

  private stopNow(error: ServerInfo['error']): void {
    this.engine.kill();
    this.setServer('stopped', { pid: null, url: null, started_at_ms: null, load: null, error });
  }

  private beginLoad(restarting: boolean): void {
    this.admin = { ...this.admin, restart_needed: false };
    this.clearAlert('card-timeout');
    this.engine.kill();
    const total = this.models.find((m) => m.id === this.server.model_id)?.size_gb ?? 41.2;
    const started = this.now();
    let done = 0;
    this.setServer(restarting ? 'restarting' : 'loading', { pid: 4128, error: null, started_at_ms: null });
    if (this.scenario === 'loading') {
      this.setServer('loading', {
        load: { stage: 'Loading weights', done_gb: 8.2, total_gb: 14.2, eta_s: 40, last_load_s: 71 },
      });
      return;
    }
    const step = () => {
      if (this.server.state === 'stopped') return;
      done = Math.min(total, done + total / 6);
      this.setServer(restarting ? 'restarting' : 'loading', {
        load: {
          stage: 'Loading weights',
          done_gb: done,
          total_gb: total,
          eta_s: Math.round(((total - done) / total) * 3),
          last_load_s: 71,
        },
      });
      if (done < total) return this.after(220, step);
      this.setServer('warming', { load: null });
      this.after(400, () => {
        const id = this.server.model_id ?? FLASH;
        const saved = this.settingsOf(id);
        this.engine.alive = true;
        this.engine.modelId = id;
        this.engine.running = clone(saved.values);
        this.engine.presetName = saved.preset?.name ?? '';
        this.engine.startedAt = started;
        this.engine.setState('serving');
        for (const sub of this.subs) this.attachEngine(sub);
        this.undo.delete(id);
        this.setServer('serving', { url: 'http://0.0.0.0:8000', started_at_ms: started });
        this.note('ok', `Restarted with preset ${this.serverInfo().preset?.label ?? ''}`.trim());
      });
    };
    this.after(150, step);
  }

  private write(modelId: string, values: SettingValues, preset: SavedSettings['preset']): SavedSettings {
    const old = this.settingsOf(modelId);
    const stack = this.undo.get(modelId) ?? [];
    this.undo.set(modelId, [...stack, old].slice(-20));
    const next: SavedSettings = {
      ...old,
      version: old.version + 1,
      saved_at_ms: this.now(),
      values: clone(values),
      preset,
    };
    this.saved.set(modelId, next);
    this.broadcast('settings', { model_id: modelId, version: next.version });
    this.pushServer();
    return next;
  }

  private findPreset(id: string): { modelId: string; preset: Preset } {
    for (const [modelId, list] of Object.entries(this.presets)) {
      const preset = list.find((p) => p.id === id);
      if (preset) return { modelId, preset };
    }
    throw new HttpError(404, 'not_found', 'This preset no longer exists.');
  }

  private job(
    kind: 'bench' | 'lab',
    id: Record<string, unknown>,
    phases: string[],
    finish: () => void,
  ): void {
    this.busy = true;
    let i = 0;
    const total = phases.length * 4;
    const step = () => {
      if (!this.busy) {
        this.broadcast(kind, { ...id, state: 'cancelled', phase: '', done: i, total, eta_s: null });
        return;
      }
      if (i >= total) {
        this.busy = false;
        finish();
        this.broadcast(kind, { ...id, state: 'done', phase: '', done: total, total, eta_s: 0 });
        return;
      }
      this.broadcast(kind, {
        ...id,
        state: 'running',
        phase: phases[Math.floor(i / 4)] ?? '',
        done: i,
        total,
        eta_s: Math.round(((total - i) / total) * 360),
      });
      i++;
      this.after(120, step);
    };
    step();
  }

  /* ---------- routing ---------- */

  /** True when the request was for this backend. */
  handle(req: IncomingMessage, res: ServerResponse): boolean {
    const url = new URL(req.url ?? '/', 'http://console');
    const path = url.pathname;
    if (!path.startsWith('/api/') && !path.startsWith('/engine/')) return false;
    void this.route(req, res, path, url.searchParams).catch((e: unknown) => {
      if (res.headersSent) return void res.end();
      const err = e instanceof HttpError ? e : new HttpError(500, 'internal', String(e));
      json(res, err.status, { error: { code: err.code, message: err.message, details: err.details } });
    });
    return true;
  }

  private async route(
    req: IncomingMessage,
    res: ServerResponse,
    path: string,
    query: URLSearchParams,
  ): Promise<void> {
    const method = req.method ?? 'GET';
    const reading = method === 'GET' || method === 'HEAD';
    if (!reading && req.headers['x-xenithium-console'] !== '1')
      throw new HttpError(403, 'forbidden', 'This request did not come from the console.');
    if (path === '/api/session' && method === 'POST') {
      const { token } = (await body(req)) as { token?: string };
      if (this.token !== null && token !== this.token)
        throw new HttpError(
          401,
          'unauthorized',
          'That is not the console sign-in token. Check it and try again.',
        );
      this.authed = true;
      return json(res, 204, null);
    }
    if (path === '/api/session' && method === 'DELETE') {
      this.authed = false;
      for (const sub of [...this.subs]) sub('__end', null);
      return json(res, 204, null);
    }
    if (!this.authed && this.access.auth === 'token')
      throw new HttpError(401, 'unauthorized', 'Sign in with the console sign-in token.');

    if (path.startsWith('/engine/')) {
      if (!this.engine.alive) throw new HttpError(502, 'engine_unreachable', 'The server is stopped.');
      return this.engine.handle(req, res, path.slice('/engine'.length), query);
    }
    if (path === '/api/events')
      return sse(req, res, (send) => {
        const sub: Send = (event, data) => (event === '__end' ? res.end() : send(event, data));
        this.subs.add(sub);
        sub('server', this.serverInfo());
        sub('power', this.powerNow());
        for (const a of this.alerts) sub('alert', a);
        this.attachEngine(sub);
        return () => {
          this.subs.delete(sub);
          this.engineStops.get(sub)?.();
          this.engineStops.delete(sub);
        };
      });
    const payload = reading || method === 'DELETE' ? {} : ((await body(req)) as Record<string, unknown>);
    const result = this.api(method, path, query, payload);
    if (result === undefined) return json(res, 204, null);
    if (result instanceof Html) {
      res.writeHead(200, {
        'Content-Type': 'text/html; charset=utf-8',
        'Content-Disposition': `attachment; filename="${result.name}"`,
      });
      res.end(result.html);
      return;
    }
    json(res, method === 'POST' && path.startsWith('/api/server') ? 202 : 200, result);
  }

  private api(method: string, path: string, query: URLSearchParams, p: Record<string, unknown>): unknown {
    const modelId = query.get('model_id') ?? FLASH;
    const seg = path.split('/').slice(2).map(decodeURIComponent); // after /api/
    const key = `${method} ${seg[0] ?? ''}`;
    switch (key) {
      case 'GET access':
        return this.accessInfo();
      case 'PUT access':
        return this.setAccess(p);
      case 'GET keys':
        return this.keysInfo();
      case 'POST keys':
      case 'PATCH keys':
      case 'PUT keys':
      case 'DELETE keys':
        return this.changeKeys(method, seg.slice(1).join('/'), p);
      case 'GET storage':
        return { items: this.storage() };
      case 'GET machine':
        return machine;
      case 'GET models':
        return { models: this.models };
      case 'GET server':
        return this.serverInfo();
      case 'POST server':
        return this.serverAction(seg[1] ?? '', p);
      case 'GET history':
        return { points: this.engine.alive ? this.engine.history() : [] };
      case 'GET activity':
        return { entries: this.activity };
      case 'GET bands':
        return {
          model_id: modelId,
          run_id: this.runs[0]?.id ?? null,
          bands:
            this.runs.length === 0
              ? []
              : [1, 2, 4, 8, 9, 16].map((streams) => ({ streams, low_ratio: 1.19, high_ratio: 1.37 })),
        };
      case 'GET catalogue':
        return catalogue(modelId);
      case 'GET settings':
        return this.settingsOf(seg[1] ?? '');
      case 'PUT settings': {
        const id = seg[1] ?? '';
        const old = this.settingsOf(id);
        if (p.base_version !== old.version)
          throw new HttpError(
            409,
            'stale_version',
            `${old.file} changed since it was loaded. Reload it before saving.`,
          );
        return this.write(id, p.values as SettingValues, old.preset);
      }
      case 'POST settings': {
        const id = seg[1] ?? '';
        const stack = this.undo.get(id) ?? [];
        const before = stack.at(-1);
        if (!before) throw new HttpError(409, 'nothing_to_undo', 'A launch already used these settings.');
        const now = this.settingsOf(id);
        this.undo.set(id, stack.slice(0, -1));
        this.saved.set(id, { ...before, version: now.version + 1 });
        this.pushServer();
        this.broadcast('settings', { model_id: id, version: now.version + 1 });
        return this.settingsOf(id);
      }
      case 'POST plan': {
        const id = String(p.model_id);
        const values = p.values as SettingValues;
        const v = p.variants as { key: string; values: string[] } | undefined;
        return {
          plan: fakePlan(id, values),
          variants: (v?.values ?? []).map((value) => ({
            value,
            plan: fakePlan(id, { ...values, [v?.key ?? '']: value }),
          })),
        };
      }
      case 'GET presets':
        return { presets: this.presets[modelId] ?? [] };
      case 'POST presets':
        return this.presetPost(seg, p);
      case 'PATCH presets': {
        const { preset } = this.findPreset(seg[1] ?? '');
        if (typeof p.name === 'string') preset.name = p.name;
        if (typeof p.hidden === 'boolean') preset.hidden = p.hidden;
        return preset;
      }
      case 'DELETE presets': {
        const { modelId: id, preset } = this.findPreset(seg[1] ?? '');
        if (preset.source === 'builtin')
          throw new HttpError(409, 'read_only', 'Built-in presets can be hidden, not deleted.');
        this.presets[id] = (this.presets[id] ?? []).filter((x) => x !== preset);
        return undefined;
      }
      case 'GET power':
        if (seg[1] === 'tariff') return this.tariff;
        if (seg[1] === 'days') {
          // A machine set up today has no earlier days.
          const kept = this.scenario === 'empty' ? 0 : 72;
          if (!seg[2])
            return powerDays(query.get('from') ?? '', query.get('to') ?? '', this.now(), this.tariff, kept);
          const day = powerDay(seg[2], this.now(), this.tariff, kept);
          if (!day) throw new HttpError(404, 'not_found', `The energy log has nothing for ${seg[2]}.`);
          return day;
        }
        if (seg[1] === 'hour') {
          const t = powerToday(this.now(), this.tariff);
          return powerHour(this.now(), t.boards_w ?? 0, t.host_w);
        }
        {
          const t = powerToday(this.now(), this.tariff);
          const cap = Number(this.engine.running.XEN_POWER_CAP_W);
          if (Number.isFinite(cap)) t.cards = t.cards.map((c) => ({ ...c, cap_w: cap }));
          return { ...t, ...(this.frozen ? { boards_w: 535 } : {}) };
        }
      case 'PUT power':
        this.tariff = p as unknown as Tariff;
        this.broadcast('power', this.powerNow());
        return this.tariff;
      case 'GET logs':
        return { lines: this.logs.slice(-Number(query.get('limit') ?? 500)) };
      case 'GET bench':
        return this.benchGet(seg, modelId, query);
      case 'POST bench':
        return this.benchPost(seg, p);
      case 'PUT bench':
        return this.saveBenchPreset(seg[2] ?? '', p);
      case 'DELETE bench': {
        const gone = this.benchPresets.find((x) => x.id === seg[2]);
        if (gone?.source === 'builtin')
          throw new HttpError(409, 'read_only', 'Built-in benchmark presets stay.');
        this.benchPresets = this.benchPresets.filter((x) => x.id !== seg[2]);
        return undefined;
      }
      case 'GET lab':
        if (seg[1] === 'options')
          return {
            dimensions: catalogue(modelId)
              .settings.filter(
                (s) => s.relevant && s.in_plan && s.values.length > 1 && s.group !== 'Model and network',
              )
              .map((s) => ({
                key: s.key,
                name: s.name,
                values: s.values,
                reference: s.key === 'XEN_KV' ? 'bf16' : null,
              })),
            corpora: [
              { id: 'code-docs', name: 'code + docs' },
              { id: 'long-docs', name: 'long documents + code tests' },
            ],
          };
        return { experiments: this.experiments.filter((e) => e.model_id === modelId) };
      case 'POST lab':
        return this.labStart(p);
      case 'DELETE lab':
        this.experiments = this.experiments.filter((e) => e.id !== seg[2]);
        return undefined;
      default:
        throw new HttpError(404, 'not_found', `${path} is not an endpoint.`);
    }
  }

  private accessInfo(): Access {
    return { ...this.access, signed_in: this.access.auth === 'token' && this.authed };
  }

  private setAccess(p: Record<string, unknown>): Access {
    if (!this.access.can_change)
      throw new HttpError(
        403,
        'forbidden',
        this.access.cannot_change_reason ?? 'The environment decides it.',
      );
    if (p.auth === 'off') {
      if (!this.access.loopback_only && p.confirm_open !== true)
        throw new HttpError(409, 'confirm_needed', 'The console listens on the network. Confirm to open it.');
      this.token = null;
    } else {
      const wrong = badToken(String(p.token ?? ''));
      if (wrong) throw new HttpError(400, 'invalid', wrong);
      this.token = String(p.token);
      this.authed = true; // the browser that set it stays signed in
    }
    this.access = {
      ...this.access,
      auth: this.token === null ? 'off' : 'token',
      source: 'file',
      changed_at_ms: null,
    };
    this.note('ok', this.token === null ? 'Console sign-in turned off' : 'Console sign-in token set');
    return this.accessInfo();
  }

  private keysInfo(): ServerKeys {
    const supported = this.scenario !== 'minimal';
    const today = powerToday(this.now(), this.tariff).clients;
    return {
      supported,
      unsupported_reason: supported ? null : 'Engine 9e542a1 was built before keys. Update it to use them.',
      can_change: true,
      cannot_change_reason: null,
      require: this.requireKey,
      keys: this.apiKeys.map((k) => {
        const c = today.find((x) => x.client === k.name);
        return { ...k, requests_today: c?.requests ?? 0, cost_today: c?.cost ?? null };
      }),
      admin: this.admin,
    };
  }

  private changeKeys(method: string, id: string, p: Record<string, unknown>): ServerKeys {
    if (id === 'admin/regenerate') {
      if (!this.admin.can_change)
        throw new HttpError(
          403,
          'forbidden',
          this.admin.cannot_change_reason ?? 'The environment decides it.',
        );
      this.admin = {
        ...this.admin,
        changed_at_ms: this.now(),
        restart_needed: this.engine.alive,
      };
      this.note('info', 'Server admin token regenerated');
    } else if (id === 'require') {
      if (p.require === true && !this.apiKeys.some((k) => k.enabled))
        throw new HttpError(409, 'no_keys', 'Add a key first, or no client could use the server.');
      this.requireKey = p.require === true;
      this.note('info', this.requireKey ? 'API keys required' : 'API keys optional');
    } else if (method === 'POST') {
      const name = String(p.name ?? '').trim();
      const key = String(p.key ?? '');
      const wrong =
        badKeyName(
          name,
          this.apiKeys.map((k) => k.name),
        ) ?? badToken(key);
      if (wrong) throw new HttpError(400, 'invalid', wrong);
      this.apiKeys = [
        ...this.apiKeys,
        {
          id: `key:${++this.seq}`,
          name,
          hint: keyHint(key),
          enabled: true,
          created_at_ms: this.now(),
          last_used_at_ms: null,
        },
      ];
      this.note('info', `API key added: ${name}`);
    } else {
      const k = this.apiKeys.find((x) => x.id === id);
      if (!k) throw new HttpError(404, 'not_found', 'That key is gone.');
      const left = this.apiKeys.filter((x) => x !== k && x.enabled).length;
      if (this.requireKey && left === 0 && (method === 'DELETE' || p.enabled === false))
        throw new HttpError(
          409,
          'last_key',
          'It is the last key that is on, and every client needs one. Add another, or stop asking for keys first.',
        );
      this.apiKeys =
        method === 'DELETE'
          ? this.apiKeys.filter((x) => x !== k)
          : this.apiKeys.map((x) => (x === k ? { ...x, enabled: p.enabled === true } : x));
      this.note('info', method === 'DELETE' ? `API key deleted: ${k.name}` : `API key changed: ${k.name}`);
    }
    return this.keysInfo();
  }

  /** The paths the API specifies. This fake writes none of them. */
  private storage(): StorageItem[] {
    const item = (
      id: string,
      what: string,
      path: string,
      written_by: StorageItem['written_by'],
      bytes: number | null,
    ): StorageItem => ({ id, what, path, written_by, exists: bytes !== null, bytes });
    return [
      item('settings', 'Server settings, one file per model', 'models/<model>.env', 'console', 1840),
      item(
        'versions',
        'Earlier versions of them, for Undo',
        'models/console/versions/<model>/',
        'console',
        9120,
      ),
      item('builtin', 'Built-in presets', 'models/presets/<model>.env', 'engine', 4210),
      item(
        'presets',
        'Your presets and imported ones',
        'models/user-presets/<model>/*.json',
        'console',
        6022,
      ),
      item(
        'console',
        "The console's admin token for the server, access and tariff",
        'models/console/console.json',
        'console',
        612,
      ),
      item(
        'keys',
        'API keys of the server, as hashes',
        'models/console/keys.json',
        'console',
        this.apiKeys.length > 0 ? 388 : null,
      ),
      item('energy', 'Energy log, one file per day', 'models/console/energy/<date>.jsonl', 'console', 48211),
      item('runs', 'Benchmark runs', 'models/console/bench/runs/<id>/', 'console', 381204),
      item(
        'bench-presets',
        'Your benchmark presets',
        'models/console/bench/presets/*.json',
        'console',
        this.benchPresets.length > 2 ? 420 : null,
      ),
      item('lab', 'Lab experiments', 'models/console/lab/<id>.json', 'console', 20480),
      item(
        'logs',
        'Logs of the server and the console',
        'models/console/logs/<date>.log',
        'console',
        1310720,
      ),
      item('console-env', "The console's address and sign-in token", 'config/console.env', 'operator', 1745),
      item(
        'env',
        'Environment of the launcher',
        'XEN_CONSOLE_TOKEN, XEN_CONSOLE_AUTH, XEN_ADMIN_TOKEN',
        'operator',
        this.access.source === 'environment' ? 11 : null,
      ),
    ];
  }

  /** Relays the engine's stream into one browser's. The real backend has one engine client for all. */
  private attachEngine(sub: Send): void {
    this.engineStops.get(sub)?.();
    this.engineStops.delete(sub);
    sub('engine.reset', { connected: this.engine.alive });
    if (!this.engine.alive) return;
    this.engineStops.set(
      sub,
      this.engine.subscribe(500, (event, data) =>
        event === '__end' ? sub('engine.reset', { connected: false }) : sub(`engine.${event}`, data),
      ),
    );
  }

  private serverAction(action: string, p: Record<string, unknown>): unknown {
    const starting = ['loading', 'restarting', 'warming', 'draining'].includes(this.server.state);
    if (action === 'launch' || action === 'restart') {
      if (starting) throw new HttpError(409, 'busy', 'The server is already starting.');
      const id = typeof p.model_id === 'string' ? p.model_id : (this.server.model_id ?? FLASH);
      const plan = fakePlan(id, this.settingsOf(id).values);
      if (!plan.loads) throw new HttpError(422, 'will_not_load', plan.problems[0]?.text ?? 'Will not load.');
      this.server.model_id = id;
      if (action === 'restart' && this.server.state === 'serving') {
        this.engine.setState('draining');
        this.setServer('draining');
        this.after(500, () => {
          this.engine.setState('draining', true);
          this.beginLoad(true);
        });
      } else this.beginLoad(false);
      return {};
    }
    if (action === 'stop' || action === 'cancel') {
      this.note('info', action === 'stop' ? 'Stopped' : 'Load cancelled');
      this.stopNow(null);
      return {};
    }
    throw new HttpError(404, 'not_found', `${action} is not an action.`);
  }

  private presetPost(seg: string[], p: Record<string, unknown>): unknown {
    if (seg[1] === 'import') {
      const parsed = parsePresetFile(JSON.stringify(p.content), String(p.file_name));
      if (!parsed.ok) throw new HttpError(400, 'invalid', parsed.text);
      const { file } = parsed;
      const known = file.model ? this.models.find((m) => m.id === file.model?.id) : undefined;
      const under = known?.id ?? (typeof p.model_id === 'string' ? p.model_id : FLASH);
      const preset: Preset = {
        id: `import:${++this.seq}`,
        source: 'import',
        name: file.name,
        description: null,
        tag: null,
        file_name: String(p.file_name),
        saved_at_ms: this.now(),
        run_id: null,
        hidden: false,
        foreign_model: file.model && !known ? file.model.id : null,
        model: file.model,
        machine: file.machine,
        engine: file.engine,
        settings: file.settings,
        results: file.results,
      };
      (this.presets[under] ??= []).push(preset);
      return { preset, filed_under: under };
    }
    if (seg[2] === 'apply') {
      const { preset } = this.findPreset(seg[1] ?? '');
      const id = String(p.model_id);
      const old = this.settingsOf(id);
      if (p.base_version !== old.version)
        throw new HttpError(
          409,
          'stale_version',
          `${old.file} changed since it was loaded. Check the changes again.`,
        );
      const changed = p.changes as SettingValues;
      const values = { ...old.values, ...changed };
      const plan = fakePlan(id, values);
      if (!plan.loads) throw new HttpError(422, 'will_not_load', plan.problems[0]?.text ?? 'Will not load.');
      const total = Number(p.total);
      const ticked = Object.keys(changed).length;
      return this.write(id, values, {
        id: preset.id,
        name: preset.run_id !== null ? `Run ${preset.run_id}` : preset.name,
        applied: ticked < total ? { ticked, total } : null,
      });
    }
    const id = String(p.model_id);
    const name = String(p.name);
    const list = (this.presets[id] ??= []);
    if (list.some((x) => x.source === 'user' && x.name === name))
      throw new HttpError(409, 'exists', `A preset named "${name}" exists. Choose another name.`);
    const results = (p.results as Preset['results']) ?? null;
    // A run's settings are filed under From benchmarks; a copy of one is the user's own.
    const runId = results?.run_id ?? null;
    const fromRun = runId !== null && !list.some((x) => x.run_id === runId);
    const preset: Preset = {
      id: fromRun ? `bench:${runId}` : `user:${++this.seq}`,
      source: fromRun ? 'bench' : 'user',
      name,
      description: null,
      tag: null,
      file_name: null,
      saved_at_ms: this.now(),
      run_id: fromRun ? runId : null,
      hidden: false,
      foreign_model: null,
      model: (p.model as Preset['model']) ?? { id },
      machine: (p.machine as Preset['machine']) ?? null,
      engine: (p.engine as Preset['engine']) ?? null,
      settings: p.settings as SettingValues,
      results,
    };
    list.push(preset);
    if (p.make_active === true) {
      const old = this.settingsOf(id);
      this.saved.set(id, { ...old, preset: { id: preset.id, name, applied: null } });
      this.pushServer();
    }
    return preset;
  }

  private benchGet(seg: string[], modelId: string, query: URLSearchParams): unknown {
    if (seg[1] === 'options') return { corpora, scenarios, suites };
    if (seg[1] === 'presets')
      return {
        presets: this.benchPresets.map((x) => ({
          ...x,
          ...estimate(x.spec),
          cannot_run: cannotRun(x.spec, this.maxContextOf(modelId)),
        })),
      };
    if (seg[2] === undefined) return { runs: this.runs.filter((r) => r.model.id === modelId) };
    const run = this.runs.find((r) => r.id === Number(seg[2]));
    if (!run) throw new HttpError(404, 'not_found', 'This run no longer exists.');
    if (seg[3] === 'export.json')
      return {
        format: 'xenithium.bench/1',
        ...run,
        server_config: { model: run.model, settings: run.settings },
      };
    const against = query.get('against');
    return new Html(
      `run-${run.id}.html`,
      `<!doctype html><meta charset="utf-8"><title>Run ${run.id}</title><h1>Run ${run.id}${against ? ` against run ${Number(against)}` : ''}</h1><p>Placeholder: the real report comes from blueshift-bench.</p>`,
    );
  }

  private benchPost(seg: string[], p: Record<string, unknown>): unknown {
    if (seg[3] === 'cancel') {
      this.busy = false;
      return {};
    }
    if (seg[1] === 'estimate') {
      const spec = p.spec as BenchSpec;
      return {
        ...estimate(spec),
        steps: this.benchSteps(spec),
        cannot_run: cannotRun(spec, this.maxContextOf(String(p.model_id))),
      };
    }
    if (seg[1] === 'presets') return this.saveBenchPreset(null, p);
    if (seg[1] === 'import') {
      const c = p.content as Partial<BenchRun> & { format?: string };
      if (!c.results || !c.model || !c.machine || !c.corpus)
        throw new HttpError(
          400,
          'invalid',
          `${String(p.file_name)} is not a benchmark result. Choose a results.json.`,
        );
      const run = { ...(c as BenchRun), id: ++this.seq, imported: true, file_name: String(p.file_name) };
      this.runs.push(run);
      return run;
    }
    if (this.busy)
      throw new HttpError(
        409,
        'busy',
        'Another benchmark or experiment is running. Wait for it or cancel it.',
      );
    const id = Math.max(150, ...this.runs.filter((r) => !r.imported).map((r) => r.id)) + 1;
    const modelId = String(p.model_id);
    const list = this.presets[modelId] ?? [];
    const preset = list.find((x) => x.id === p.preset_id);
    const base = runs[1] as BenchRun;
    const work = this.benchPresets.find((x) => x.id === p.bench_preset_id);
    if (!work) throw new HttpError(404, 'not_found', 'This benchmark preset no longer exists.');
    const { spec } = work;
    const corpus = corpora.find((c) => c.id === spec.corpus_id) ?? { id: '', name: '', hash: '' };
    const streams = isScenarioSpec(spec) ? this.sweptStreams(spec.steps) : spec.streams;
    this.job('bench', { run_id: id }, phases(spec, scenarios), () => {
      this.runs.unshift({
        ...clone(base),
        id,
        name: preset?.name ?? 'Current settings',
        preset: preset?.name ?? null,
        corpus: { ...corpus, size: 'medium' },
        bench: {
          name: work.name,
          prompt_tokens: spec.prompt_tokens ?? null,
          output_tokens: spec.output_tokens ?? null,
          repeats: isScenarioSpec(spec) ? null : spec.repeats,
          steps: this.benchSteps(spec),
        },
        settings: { ...this.settingsOf(modelId).values, ...(preset?.settings ?? {}) },
        finished_at_ms: this.now(),
        results: {
          ...base.results,
          streams: streams.map((n) => {
            const all = Math.round(187 * n ** 0.79);
            return { streams: n, all_tok_s: all, per_stream_tok_s: all / n };
          }),
        },
      });
      this.note('ok', `Benchmark run ${id} finished`);
    });
    return { run_id: id };
  }

  private maxContextOf(modelId: string): number | null {
    return this.models.find((m) => m.id === modelId)?.max_context_tokens ?? null;
  }

  /** The phases a spec runs, as the console lists them: a step's title is its scenario's. */
  private benchSteps(spec: BenchSpec): BenchPhaseStep[] {
    if (!isScenarioSpec(spec)) return stepsOfSimple(spec);
    return spec.steps.map((s) => ({
      ...s,
      title: scenarios.find((x) => x.id === s.scenario)?.title ?? s.scenario,
    }));
  }

  /** The stream counts a scenario run measures: its concurrency steps' levels, and one stream. */
  private sweptStreams(steps: BenchStep[]): number[] {
    const levels = steps
      .filter((s) => s.scenario === 'concurrency')
      .flatMap((s) => (s.params.levels ?? '1,2,4,8,16').split(',').map(Number));
    return [...new Set([1, ...levels])].sort((a, b) => a - b);
  }

  private saveBenchPreset(id: string | null, p: Record<string, unknown>): BenchPreset {
    const name = String(p.name).trim();
    const spec = p.spec as BenchSpec;
    const errors = isScenarioSpec(spec)
      ? readScenarioDraft(toScenarioDraft(name, spec), scenarios).errors
      : readDraft(toDraft(name, spec), null).errors;
    const wrong = Object.values(errors)[0];
    if (wrong) throw new HttpError(400, 'invalid', wrong);
    if (this.benchPresets.some((x) => x.name === name && x.id !== id))
      throw new HttpError(409, 'exists', `A benchmark preset named "${name}" exists. Choose another name.`);
    const saved = { id: id ?? `user:${++this.seq}`, source: 'user' as const, name, spec };
    if (id === null) this.benchPresets = [...this.benchPresets, saved];
    else {
      const old = this.benchPresets.find((x) => x.id === id);
      if (!old) throw new HttpError(404, 'not_found', 'This benchmark preset no longer exists.');
      if (old.source === 'builtin')
        throw new HttpError(409, 'read_only', 'Built-in benchmark presets can be copied, not changed.');
      this.benchPresets = this.benchPresets.map((x) => (x.id === id ? saved : x));
    }
    return { ...saved, ...estimate(spec) };
  }

  private labStart(p: Record<string, unknown>): unknown {
    if (this.busy)
      throw new HttpError(
        409,
        'busy',
        'Another benchmark or experiment is running. Wait for it or cancel it.',
      );
    const id = `exp-${++this.seq}`;
    const cat = catalogue(String(p.model_id));
    const def = cat.settings.find((s) => s.key === p.key);
    const shape = experiments[1] as LabExperiment;
    this.job('lab', { experiment_id: id }, ['Baseline', 'Candidate', 'Comparing output'], () => {
      this.experiments.unshift({
        ...clone(shape),
        id,
        model_id: String(p.model_id),
        name: def?.name ?? String(p.key),
        key: String(p.key),
        baseline: String(p.baseline),
        candidate: String(p.candidate),
        corpus: `${String(p.corpus_id)}, same seed`,
        finished_at_ms: this.now(),
      });
    });
    return { experiment_id: id };
  }
}

class Html {
  readonly name: string;
  readonly html: string;
  constructor(name: string, html: string) {
    this.name = name;
    this.html = html;
  }
}

class HttpError extends Error {
  readonly status: number;
  readonly code: string;
  readonly details: string | null;
  constructor(status: number, code: string, message: string, details: string | null = null) {
    super(message);
    this.status = status;
    this.code = code;
    this.details = details;
  }
}
