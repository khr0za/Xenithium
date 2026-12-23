// Changed by khr0za.
/**
 * The fake engine's request traces (generation-trace levels, the request trace), devices and model shapes.
 * Deterministic: the same prompt gives the same trace, so tests and screenshots are stable. Numbers follow
 * the reference screen and are illustrative, not measured.
 */
import type {
  Device,
  KernelKind,
  Model,
  ModelShape,
  TraceDone,
  TraceKernel,
  TraceLayer,
  TraceLevel,
  TraceRequest,
  TraceScores,
  TraceStep,
  TraceStepDetail,
  TraceTokens,
} from '../../src/lib/api/types.ts';
import { FLASH, SWIFT } from './data.ts';

/* ---------- small helpers ---------- */

export function rng(seed: number): () => number {
  let s = seed | 0;
  return () => {
    s = (s + 0x6d2b79f5) | 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function hash(s: string): number {
  let h = 2166136261;
  for (const ch of s) {
    h ^= ch.charCodeAt(0);
    h = Math.imul(h, 16777619);
  }
  return h >>> 0;
}

/** The fake's tokenizer: words with their leading space, numbers, signs and line breaks. */
export const tokenize = (s: string): string[] => s.match(/\n|\s?[A-Za-z']+|\s?\d+|\s?[^\sA-Za-z\d]/g) ?? [];
export const tokenId = (t: string): number => 200 + (hash(t) % 150000);

/* ---------- devices endpoint: the machine's cards ---------- */

export function devices(at: number, counters = true): Device[] {
  return [0, 1, 2, 3].map((index) => ({
    index,
    name: 'Intel(R) Arc(TM) Pro B70 Graphics',
    pci: `0000:${(0x03 + index * 0x10).toString(16).padStart(2, '0')}:00.0`,
    generation: 'xe2',
    xe_cores: 32,
    xve_per_core: 8,
    xmx_per_core: 8,
    threads_per_xve: 8,
    clock_mhz_max: 2800,
    vram_gib: 32,
    bandwidth_measured_gbps: 604,
    bandwidth_measured_at_ms: at,
    pcie: { gen: 5, width: 16 },
    timestamps: true,
    busy_counters: counters,
  }));
}

/* ---------- model shapes ---------- */

export function shapeOf(m: Model): ModelShape {
  const base = { id: m.id, arch: m.arch, weights_id: m.weights_id, max_context_tokens: m.max_context_tokens };
  const every4 = (n: number) =>
    Array.from({ length: n }, (_, i) => ({ kind: (i + 1) % 4 === 0 ? 'attention' : 'gdn' }) as const);
  if (m.id === FLASH)
    return {
      ...base,
      layers: every4(48),
      hidden_size: 2048,
      vocab_size: 151936,
      attention_heads: 16,
      kv_heads: 2,
      head_dim: 256,
      gdn_heads: 32,
      experts: 512,
      experts_per_token: 10,
      shared_experts: 1,
      intermediate_size: 512,
      expert_placement: [0, 1, 2, 3].map((card) => ({ card, first: card * 128, last: card * 128 + 127 })),
    };
  if (m.id === SWIFT)
    return {
      ...base,
      layers: every4(64),
      hidden_size: 5120,
      vocab_size: 151936,
      attention_heads: 24,
      kv_heads: 4,
      head_dim: 256,
      gdn_heads: 48,
      experts: 0,
      experts_per_token: 0,
      shared_experts: 0,
      intermediate_size: 17408,
      expert_placement: [],
    };
  return {
    ...base,
    layers: Array.from({ length: 32 }, () => ({ kind: 'attention' }) as const),
    hidden_size: 4096,
    vocab_size: 128256,
    attention_heads: 32,
    kv_heads: 8,
    head_dim: 128,
    gdn_heads: null,
    experts: 0,
    experts_per_token: 0,
    shared_experts: 0,
    intermediate_size: 14336,
    expert_placement: [],
  };
}

/* ---------- replies ---------- */

interface AnswerToken {
  t: string;
  draft: boolean;
}

/** The chat recording keeps each word's space after it; the model's tokenizer puts it before ("·speed"). */
export function leadingSpaces(tokens: AnswerToken[]): AnswerToken[] {
  const tail = /[ \t]+$/;
  return tokens.map((x, i) => {
    const before = i > 0 ? (tail.exec(tokens[i - 1]!.t)?.[0] ?? '') : '';
    return { ...x, t: before + x.t.replace(tail, '') };
  });
}

const EXAMPLES: Record<string, string> = {
  'Write a one-line slogan for a fast server': ' Every word, as fast as the memory allows.',
  'Write a haiku about GPU cores':
    '\nThirty-two small cores\nwake to read the weights once more,\none token at a time.',
};
const GENERIC =
  ' This reply is recorded for the fake engine. With blueshift-server, the engine writes it and the trace shows every step.';
const WRONG = [' for', ' in', ' memory', ' the', ' cache', ' that', ' is', ' each', ' a', ' of'];
const ALTS = (
  ' memory cache active attention current weights whole pool layer same cost time size read model page quick' +
  ' steady small bright step bytes speed load fast slow long short full empty new old next last first more less' +
  ' all only just once still even also then when while where which what how why this that these those its their' +
  ' our your work run reads writes holds keeps takes gives'
)
  .split(' ')
  .filter(Boolean)
  .map((w) => ` ${w}`);

/** The reply a prompt gets: the chat's recording for its question, the examples', or a generic one. */
export function answerFor(prompt: string, recorded: AnswerToken[], recordedFor: string): AnswerToken[] {
  const p = prompt.trim();
  if (p === recordedFor) return recorded;
  const text = EXAMPLES[p] ?? GENERIC;
  // Which words the drafter guessed right: as often as MTP depth 3 does on this kind of text.
  const R = rng(hash(p) + 41);
  const out: AnswerToken[] = [];
  const toks = tokenize(text);
  let i = 0;
  while (i < toks.length) {
    let a = 0;
    while (a < 3 && R() < 0.64) a++;
    a = Math.min(a, toks.length - i - 1);
    for (let k = 0; k < a; k++) out.push({ t: toks[i + k]!, draft: true });
    out.push({ t: toks[i + a]!, draft: false });
    i += a + 1;
  }
  return out;
}

/* ---------- one traced request ---------- */

const KEYWORDS =
  /KV|pool|decode|bigger|slow|slogan|server|fast|memory|haiku|GPU|cores|weights|reads|pages|step|speed|bytes/;
const FLOOR_MS = 8.9;
const BW_GBPS = 604;

interface KernelPlan {
  name: string;
  kind: KernelKind;
  wg: number;
  us: number;
  /** Bound by bandwidth: runs at this many × its floor */
  ratio: number | null;
  /** Card 1 only */
  one?: boolean;
}

export interface RecordOptions {
  id: string;
  model: Model;
  prompt: string;
  answer: AnswerToken[];
  cached: number;
  level: TraceLevel;
  capped: boolean;
  temperature: number;
  topP: number;
  seed: number;
  startedAt: number;
  /** ms between steps becoming available */
  pace: number;
  streams: number;
  /** The cards' busy counters are readable */
  counters?: boolean;
}

export class TraceRecord {
  readonly id: string;
  readonly shape: ModelShape;
  readonly level: TraceLevel;
  readonly request: TraceRequest;
  readonly tokens: TraceTokens;
  readonly steps: TraceStep[] = [];
  readonly startedAt: number;
  readonly pace: number;
  /** Set when the server stops mid-trace */
  stoppedAtStep: number | null = null;
  private readonly prompt: string[];
  private readonly answer: AnswerToken[];
  private readonly cached: number;
  private readonly opts: RecordOptions;
  private readonly details = new Map<number, TraceStepDetail>();

  constructor(o: RecordOptions) {
    this.opts = o;
    this.id = o.id;
    this.shape = shapeOf(o.model);
    this.level = o.level;
    this.startedAt = o.startedAt;
    this.pace = o.pace;
    this.cached = o.cached;
    this.prompt = tokenize(o.prompt);
    this.answer = leadingSpaces(o.answer);
    this.request = {
      schema: 'xenithium.trace/1',
      id: o.id,
      level: o.level,
      capped: o.capped,
      model: o.model.id,
      cards: o.model.cards,
      sampling: { temperature: o.temperature, top_p: o.topP, top_k: null, seed: o.seed },
      drafter: { name: 'MTP', depth: 3 },
      started_at_ms: o.startedAt,
    };
    this.tokens = {
      prompt: this.prompt.map((t) => ({ id: tokenId(t), text: t })),
      cached_tokens: o.cached,
    };
    this.build();
  }

  /** Real time, even when the fake's clock stands still, so a reply still comes step by step. */
  private readonly realStart = Date.now();

  /** How many steps have run so far. */
  available(): number {
    const n = Math.min(this.steps.length, Math.floor((Date.now() - this.realStart) / this.pace) + 1);
    return this.stoppedAtStep === null ? n : Math.min(n, this.stoppedAtStep);
  }

  done(): TraceDone {
    if (this.stoppedAtStep !== null)
      return { finish: 'error', steps: this.stoppedAtStep, dropped_steps: 0, reason: 'restarted' };
    return { finish: 'stop', steps: this.steps.length, dropped_steps: 0, reason: null };
  }

  private build(): void {
    const o = this.opts;
    const R = rng(hash(this.prompt.join('')) + 7);
    const promptEnd = this.cached + this.prompt.length;
    const first = this.answer[0]!;
    // Step 1 reads the prompt and writes the first token.
    this.steps.push({
      step: 1,
      phase: 'prefill',
      t_ms: 0,
      step_ms: round(FLOOR_MS * 1.28 * 2.1 + this.prompt.length * 0.05, 2),
      capture_ms: o.level === 'full' ? 3.1 : 0.4,
      decode_floor_ms: null,
      streams: 1,
      rows_total: this.prompt.length,
      rows: this.prompt.map((t, i) => ({
        row: i,
        token_id: tokenId(t),
        text: t,
        kind: 'prompt',
        position: this.cached + i,
      })),
      drafts: [],
      out: [{ token_id: tokenId(first.t), text: first.t, source: 'model' }],
    });
    let p = 1;
    let t = this.steps[0]!.step_ms;
    while (p < this.answer.length) {
      let a = 0;
      while (this.answer[p + a]?.draft && a < 3 && p + a < this.answer.length - 1) a++;
      const own = this.answer[p + a]!;
      const accepted = this.answer.slice(p, p + a);
      const drafts = accepted.map((x) => ({ token_id: tokenId(x.t), text: x.t, accepted: true }));
      if (a < 3) {
        let w = WRONG[(p * 7 + a) % WRONG.length]!;
        if (w === own.t) w = ' then';
        drafts.push({ token_id: tokenId(w), text: w, accepted: false });
      }
      const last = this.answer[p - 1]!;
      const pos0 = promptEnd + p - 1;
      const ratio = 1.23 + R() * 0.12;
      const streams = Math.max(1, o.streams - (R() < 0.3 ? 1 : 0));
      const stepMs = round(FLOOR_MS * ratio, 2);
      this.steps.push({
        step: this.steps.length + 1,
        phase: 'decode',
        t_ms: round(t, 1),
        step_ms: stepMs,
        capture_ms: round(stepMs * (o.level === 'full' ? 0.13 : 0.02), 2),
        decode_floor_ms: FLOOR_MS,
        streams,
        rows_total: 4 * streams - Math.round(R() * 3),
        rows: [
          { row: 0, token_id: tokenId(last.t), text: last.t, kind: 'last', position: pos0 },
          ...drafts.map((d, i) => ({
            row: i + 1,
            token_id: d.token_id,
            text: d.text,
            kind: 'draft' as const,
            position: pos0 + 1 + i,
          })),
        ],
        drafts,
        out: [...accepted, own].map((x, i) => ({
          token_id: tokenId(x.t),
          text: x.t,
          source: i < a ? 'draft' : 'model',
        })),
      });
      t += stepMs + 0.3;
      p += a + 1;
    }
  }

  /** Text of every position this step can see: cached ones are unnamed. */
  private context(stepIndex: number): string[] {
    const before = this.steps.slice(0, stepIndex).flatMap((s) => s.out.map((x) => x.text));
    return [...Array.from({ length: this.cached }, () => ''), ...this.prompt, ...before];
  }

  detail(n: number): TraceStepDetail | null {
    const s = this.steps[n - 1];
    if (!s) return null;
    const hit = this.details.get(n);
    if (hit) return hit;
    const full = this.level === 'full';
    const shape = this.shape;
    const cards = this.request.cards;
    const R = rng(n * 977 + hash(this.id));
    const rows = s.rows.length;
    // Rows that are scored: the last prompt token, or the newest word and each guess up to the first miss.
    const scored =
      s.phase === 'prefill' ? [rows - 1] : s.rows.map((_, i) => i).filter((i) => i < s.out.length);

    const ctx = this.context(n - 1);
    const layers: TraceLayer[] = shape.layers.map((l, li) => {
      const layer = li + 1;
      const LR = rng(n * 71 + layer * 5);
      const router =
        shape.experts > 0
          ? s.rows.map(() => {
              const set = new Set<number>();
              while (set.size < shape.experts_per_token) set.add(Math.floor(LR() * shape.experts));
              const ws = [...set].map((e) => [e, 0.4 + LR()] as [number, number]);
              const z = ws.reduce((a, [, w]) => a + w, 0);
              return {
                experts: ws
                  .map(([e, w]) => [e, round(w / z, 4)] as [number, number])
                  .sort((x, y) => y[1] - x[1]),
                shared: true,
              };
            })
          : null;
      const out: TraceLayer = {
        layer,
        kind: l.kind,
        residual_rms: s.rows.map((_, i) => round(0.8 + layer * 0.06 + i * 0.01 + LR() * 0.2, 3)),
        router,
      };
      if (full && l.kind === 'attention') {
        out.attention = {
          kv_pages_read: Math.ceil((ctx.length + rows) / 64),
          heads: Array.from({ length: shape.attention_heads }, (_, h) => ({
            head: h,
            card: Math.floor((h * cards) / shape.attention_heads),
            rows: s.rows.map((r) => ({ keys: topKeys(ctx, r.position, s.rows, h, layer, n) })),
          })),
        };
      }
      if (full && l.kind === 'gdn')
        out.state = {
          delta_norm: Array.from({ length: shape.gdn_heads ?? 16 }, () => round(0.02 + LR() * 0.3, 4)),
        };
      return out;
    });

    const scores: TraceScores[] = scored.map((ri) => {
      const SR = rng(n * 977 + ri * 31 + hash(s.rows[ri]!.text));
      const pick = s.phase === 'prefill' ? s.out[0]! : s.out[ri]!;
      const base = 14 + SR() * 4;
      const list: [number, string, number][] = [
        [pick.token_id, pick.text, round(base + 1.6 + SR() * 1.8, 3)],
      ];
      ALTS.filter((w) => w !== pick.text)
        .map((w) => [SR(), w] as const)
        .sort((x, y) => x[0] - y[0])
        .slice(0, 63)
        .forEach(([, w], i) => list.push([tokenId(w), w, round(base + 0.9 - i * 0.35 - SR() * 0.5, 3)]));
      list.sort((x, y) => y[2] - x[2]);
      const kept = keptByTopP(
        list.map((x) => x[2]),
        this.request.sampling.temperature,
        this.request.sampling.top_p ?? 1,
      );
      const nextDraft = s.phase === 'decode' ? s.drafts[ri] : undefined;
      const draftAt = nextDraft ? list.findIndex((x) => x[1] === nextDraft.text) : -1;
      return {
        row: ri,
        top: list,
        kept,
        pick: list.findIndex((x) => x[1] === pick.text),
        draft: draftAt < 0 ? null : draftAt,
      };
    });

    const embedding = full
      ? s.rows.map((r) => {
          const ER = rng(r.token_id);
          return Array.from({ length: 64 }, () => round((ER() - 0.5) * 2.4, 4));
        })
      : null;

    const kernels = Array.from({ length: cards }, (_, card) => ({
      card,
      kernels: this.kernelsFor(s, card, R),
    }));
    const busy = Array.from({ length: cards }, (_, card) =>
      this.opts.counters === false
        ? null
        : {
            card,
            window_ms: s.step_ms,
            xve_busy: round(0.62 + R() * 0.1, 3),
            xmx_busy: round(0.28 + R() * 0.08, 3),
          },
    );
    const d: TraceStepDetail = {
      schema: 'xenithium.trace-step/1',
      step: n,
      level: this.level,
      layers,
      scores,
      embedding,
      kernels,
      busy,
    };
    this.details.set(n, d);
    return d;
  }

  /** One card's kernels for one step, start to end, in µs. */
  private kernelsFor(s: TraceStep, card: number, R: () => number): TraceKernel[] {
    const shape = this.shape;
    const moe = shape.experts > 0;
    const plan: (KernelPlan & { layer: number | null })[] = [
      { name: 'embed_lookup', kind: 'other', wg: 8, us: 4, ratio: null, one: true, layer: null },
    ];
    shape.layers.forEach((l, li) => {
      const layer = li + 1;
      const A = l.kind === 'attention';
      plan.push(
        { layer, name: 'rms_norm', kind: 'other', wg: s.rows.length * 8, us: 6, ratio: null },
        {
          layer,
          name: A ? 'qkv_gemv_int4' : 'gdn_in_gemv_int4',
          kind: 'weights',
          wg: 96,
          us: A ? 24 : 28,
          ratio: 1.08,
        },
        A
          ? { layer, name: 'kv_write_int8', kind: 'kv', wg: 16, us: 4, ratio: null }
          : { layer, name: 'gdn_state_update', kind: 'other', wg: 8, us: 4, ratio: null },
        A
          ? { layer, name: 'paged_attention_int8', kind: 'kv', wg: 128, us: 35, ratio: 1.21 }
          : { layer, name: 'gdn_conv_scan', kind: 'other', wg: 64, us: 18, ratio: null },
        { layer, name: A ? 'o_gemv_int4' : 'gdn_out_gemv_int4', kind: 'weights', wg: 64, us: 16, ratio: 1.1 },
        { layer, name: 'all_reduce', kind: 'exchange', wg: 0, us: 22, ratio: null },
        { layer, name: 'rms_norm', kind: 'other', wg: s.rows.length * 8, us: 6, ratio: null },
      );
      if (moe)
        plan.push(
          { layer, name: 'router_topk', kind: 'other', wg: s.rows.length * 8, us: 8, ratio: null },
          { layer, name: 'expert_gemv_int4', kind: 'weights', wg: 320, us: 74, ratio: 1.1 },
        );
      else
        plan.push(
          { layer, name: 'ffn_up_gate_gemv_int4', kind: 'weights', wg: 512, us: 58, ratio: 1.08 },
          { layer, name: 'ffn_down_gemv_int4', kind: 'weights', wg: 256, us: 30, ratio: 1.08 },
        );
      plan.push({ layer, name: 'all_reduce', kind: 'exchange', wg: 0, us: 22, ratio: null });
    });
    plan.push(
      { layer: null, name: 'lm_head_gemv_int4', kind: 'weights', wg: 512, us: 120, ratio: 1.07 },
      { layer: null, name: 'sample_top_p', kind: 'other', wg: 4, us: 6, ratio: null, one: true },
      { layer: null, name: 'draft_mtp', kind: 'weights', wg: 256, us: 40, ratio: 1.12 },
    );
    const sum = plan.reduce((a, k) => a + k.us, 0);
    const scale = (s.step_ms * 1000 * 0.97) / sum;
    const out: TraceKernel[] = [];
    let at = 0;
    for (const [i, k] of plan.entries()) {
      const us = k.us * scale * (0.95 + R() * 0.1);
      const idle = k.one && card > 0;
      const ratio = k.ratio === null ? null : k.ratio - 0.03 + R() * 0.06;
      if (!idle) {
        const floor = ratio === null ? null : us / ratio;
        out.push({
          name: k.name,
          layer: k.layer,
          kind: k.kind,
          start_us: round(at, 2),
          end_us: round(at + us, 2),
          work_groups: k.wg,
          work_group_size: k.wg === 0 ? 0 : 256,
          bytes_read: floor === null ? 0 : Math.round(floor * BW_GBPS * 1000),
          floor_us: floor === null ? null : round(floor, 2),
        });
      }
      at += us + 0.4;
      // Full level: at the end of each layer a tap copies what it produced. Kept out of step_ms.
      if (this.level === 'full' && k.layer !== null && plan[i + 1]?.layer !== k.layer) {
        const cap = 3 + R();
        out.push({
          name: 'trace_tap',
          layer: k.layer,
          kind: 'capture',
          start_us: round(at, 2),
          end_us: round(at + cap, 2),
          work_groups: 4,
          work_group_size: 64,
          bytes_read: 0,
          floor_us: null,
        });
        at += cap + 0.2;
      }
    }
    return out;
  }
}

/** The 16 earlier positions one head of one row weighs most, [position, weight]. */
function topKeys(
  ctx: string[],
  position: number,
  rows: TraceStep['rows'],
  head: number,
  layer: number,
  step: number,
): [number, number][] {
  const R = rng(step * 131 + position * 7 + head * 3 + layer);
  const seen = position + 1;
  const text = (j: number) => ctx[j] ?? rows.find((r) => r.position === j)?.text ?? '';
  const w: number[] = [];
  for (let j = 0; j < seen; j++) {
    let v = 0.05 + R() * 0.25;
    if (j === 0) v += 1.2 + (head % 3) * 0.4;
    if (j === seen - 1) v += 0.9;
    if (KEYWORDS.test(text(j))) v += 0.6 + R() * (head % 2 ? 1.4 : 0.4);
    w.push(v * v);
  }
  const z = w.reduce((a, b) => a + b, 0) || 1;
  return w
    .map((v, j) => [j, round(v / z, 5)] as [number, number])
    .sort((a, b) => b[1] - a[1])
    .slice(0, 16);
}

/** How many of the scores, highest first, top-p keeps at this temperature. */
function keptByTopP(logits: number[], temperature: number, topP: number): number {
  const mx = logits[0] ?? 0;
  const e = logits.map((z) => Math.exp((z - mx) / temperature));
  const sum = e.reduce((a, b) => a + b, 0);
  let acc = 0;
  for (let i = 0; i < e.length; i++) {
    acc += e[i]! / sum;
    if (acc >= topP) return i + 1;
  }
  return e.length;
}

function round(v: number, d: number): number {
  const f = 10 ** d;
  return Math.round(v * f) / f;
}
