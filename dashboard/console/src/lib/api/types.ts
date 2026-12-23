// Changed by khr0za.
/**
 * Every response the console reads, typed.
 * Engine shapes: docs/engine-endpoints.md.
 * Fields marked "+" go beyond AGENTS.md's list, so an engine may leave them out.
 */

/* ---------- engine: /engine/* ---------- */

export type EngineState = 'loading' | 'warming' | 'serving' | 'draining';

export interface EngineStatus {
  schema: 'xenithium.status/1';
  state: EngineState;
  started_at_ms: number;
  uptime_s: number;
  version: string;
  commit: string;
  model: { id: string; arch: string; weights_id: string | null; max_context_tokens: number } | null;
  cards: { index: number; name: string; pci: string; vram_gib: number }[];
  tp: number;
  slots: number;
  kv: KvUse | null;
  queue: QueueUse;
  settings_file: string;
  preset: string;
  exact: boolean;
  inexact_settings: string[];
}

export interface KvUse {
  pool_tokens: number;
  used_tokens: number;
  /** null when the engine does not lend KV pages (no shared pool) */
  lent_tokens: number | null;
  /** + part of used_tokens held by parked conversations */
  parked_tokens?: number | null;
}

export interface QueueUse {
  running: number;
  waiting: number;
  /** + */
  limit?: number | null;
}

export type SettingSource = 'file' | 'env' | 'flag' | 'default' | 'auto';

export interface EngineConfig {
  schema: 'xenithium.config/1';
  model: { id: string; arch: string; weights_id: string | null };
  settings: { key: string; value: string | null; source: SettingSource; resolved: string | null }[];
}

export interface LoopSeconds {
  prefill: number;
  restore: number;
  decode: number;
  idle: number;
}

export interface EngineStats {
  schema: 'xenithium.stats/1';
  t_ms: number;
  loop_seconds: LoopSeconds;
  decode_floor_ms: number | null;
  spec: {
    /** + */
    drafter?: string | null;
    /** + */
    depth?: number | null;
    positions: { position: number; drafted: number; accepted: number }[];
  } | null;
  /** + */
  prefix_cache?: { snapshots: number; host_gib: number } | null;
}

export type SlotState = 'prefill' | 'decode' | 'parked' | 'free' | 'paused';

export interface SlotInfo {
  slot: number;
  request_id: string | null;
  state: SlotState;
  tokens: number;
  context_tokens: number;
  tok_s: number | null;
  tokens_per_step: number | null;
  ttft_ms: number | null;
  /** + */
  client?: string | null;
  /** + */
  prefill_tokens?: number | null;
  /** + */
  prefill_total_tokens?: number | null;
}

export interface EngineTick {
  schema: 'xenithium.tick/1';
  t_ms: number;
  interval_ms: number;
  step_ms: { p50: number; p95: number } | null;
  decode_floor_ms: number | null;
  tokens_per_step: number | null;
  gen_tok_s: number;
  prompt_tok_s: number;
  prompt_cached_tok_s: number;
  loop_s: LoopSeconds;
  kv: KvUse;
  queue: QueueUse;
  slots: SlotInfo[];
}

export interface EngineStateEvent {
  schema: 'xenithium.state/1';
  t_ms: number;
  state: EngineState;
  idle: boolean;
}

export type AlertLevel = 'warn' | 'error';

export interface EngineAlert {
  schema: 'xenithium.alert/1';
  t_ms: number;
  id: string;
  active: boolean;
  level: AlertLevel;
  code: string;
  text: string;
  setting: string | null;
}

export interface RequestRecord {
  id: string;
  finished_at_ms: number;
  client: string | null;
  prompt_tokens: number;
  cached_tokens: number;
  completion_tokens: number;
  queue_ms: number;
  ttft_ms: number;
  e2e_ms: number;
  steps: number;
  tokens_per_step: number;
  finish: 'stop' | 'length' | 'abort' | 'error';
}

export interface EngineRequests {
  schema: 'xenithium.requests/1';
  requests: RequestRecord[];
}

/* ---------- engine: chat ---------- */

export interface ChatMessage {
  role: 'system' | 'user' | 'assistant';
  content: string;
}

export interface ChatRequest {
  model: string;
  messages: ChatMessage[];
  temperature: number;
  max_tokens: number;
  stream: true;
  stream_options: { include_usage: true };
  chat_template_kwargs: { enable_thinking: boolean };
  /** Generation trace: true means "light"; "light" and "full" also record the request for the request trace */
  xenithium?: { trace: true | TraceLevel };
  /** + the request trace's sampling record shows them */
  top_p?: number;
  seed?: number;
}

export type TokenSource = 'model' | 'draft' | 'lookup';

export interface TraceInfo {
  step: number;
  drafted: number;
  accepted: number;
  source: TokenSource;
  /** + */
  logprob?: number | null;
  /** + */
  t_ms?: number | null;
}

/** Generation trace, the first chunk of a traced request: the level that runs, and whether XEN_TRACE lowered it */
export interface TraceStart {
  trace_level: TraceLevel | 'off';
  trace_capped: boolean;
}

export interface Usage {
  prompt_tokens: number;
  completion_tokens: number;
  prompt_tokens_details?: { cached_tokens: number };
}

export interface ChatChunk {
  id: string;
  choices: {
    index: number;
    /** blueshift-server streams the thinking as `reasoning`; `reasoning_content` is the older name some servers use */
    delta: {
      role?: string;
      content?: string | null;
      reasoning?: string | null;
      reasoning_content?: string | null;
    };
    finish_reason: string | null;
  }[];
  usage?: Usage | null;
  xenithium?: TraceInfo | TraceStart;
}

/* ---------- engine: request trace (model shape, request trace, devices) ---------- */

export type TraceLevel = 'light' | 'full';

/** The devices endpoint: one card the server uses, as the driver describes it */
export interface Device {
  index: number;
  name: string;
  pci: string;
  /** "xe-hpg", "xe2", or a generation the console does not know */
  generation: string;
  xe_cores: number;
  xve_per_core: number;
  /** null when the generation is unknown: the grid then shows vector engines only */
  xmx_per_core: number | null;
  threads_per_xve: number;
  clock_mhz_max: number;
  vram_gib: number;
  bandwidth_measured_gbps: number | null;
  bandwidth_measured_at_ms: number | null;
  pcie: { gen: number; width: number } | null;
  /** What the request trace can provide on this card */
  timestamps: boolean;
  busy_counters: boolean;
}

export interface Devices {
  schema: 'xenithium.devices/1';
  devices: Device[];
}

export type LayerKind = 'attention' | 'gdn';

/** GET /v1/models/{id} with the model's shape, known at load */
export interface ModelShape {
  id: string;
  arch: string;
  weights_id: string | null;
  max_context_tokens: number;
  layers: { kind: LayerKind }[];
  hidden_size: number;
  vocab_size: number;
  attention_heads: number;
  kv_heads: number;
  /** + */
  head_dim?: number | null;
  /** + heads of a Gated DeltaNet layer */
  gdn_heads?: number | null;
  /** 0 for a dense model */
  experts: number;
  experts_per_token: number;
  shared_experts: number;
  /** + width of one expert, or of the dense feed-forward */
  intermediate_size?: number | null;
  /** Which card holds which experts */
  expert_placement: { card: number; first: number; last: number }[];
}

export interface TraceToken {
  id: number;
  text: string;
}

export type TraceRowKind = 'prompt' | 'last' | 'draft';

/** Request trace "request": who, what and how it is traced */
export interface TraceRequest {
  schema: 'xenithium.trace/1';
  id: string;
  level: TraceLevel;
  /** The level asked for was above XEN_TRACE */
  capped: boolean;
  model: string;
  cards: number;
  sampling: { temperature: number; top_p: number | null; top_k: number | null; seed: number | null };
  drafter: { name: string; depth: number } | null;
  started_at_ms: number;
}

/** Request trace "tokens" */
export interface TraceTokens {
  prompt: TraceToken[];
  /** Prompt tokens continued from the prefix cache, before prompt[0] */
  cached_tokens: number;
}

export type TracePhase = 'restore' | 'prefill' | 'decode';

/** Request trace "step": one engine step this request took part in */
export interface TraceStep {
  step: number;
  phase: TracePhase;
  t_ms: number;
  /** Without the capture kernels */
  step_ms: number;
  capture_ms: number;
  decode_floor_ms: number | null;
  /** Streams in this step, this one included */
  streams: number;
  rows_total: number;
  rows: { row: number; token_id: number; text: string; kind: TraceRowKind; position: number }[];
  drafts: { token_id: number; text: string; accepted: boolean }[];
  out: { token_id: number; text: string; source: TokenSource }[];
}

/** Request trace "done" */
export interface TraceDone {
  finish: 'stop' | 'length' | 'abort' | 'error';
  steps: number;
  dropped_steps: number;
  /** + why it ended early: "restarted", "ring" */
  reason?: string | null;
}

export type KernelKind = 'weights' | 'kv' | 'other' | 'exchange' | 'capture';

export interface TraceKernel {
  name: string;
  layer: number | null;
  kind: KernelKind;
  start_us: number;
  end_us: number;
  work_groups: number;
  work_group_size: number;
  bytes_read: number;
  /** bytes_read ÷ the card's measured bandwidth */
  floor_us: number | null;
}

export interface TraceLayer {
  layer: number;
  kind: LayerKind;
  /** One per row of the step */
  residual_rms: number[];
  /** Per row: [expert, weight] × top-k; null for a dense model */
  router: { experts: [number, number][]; shared: boolean }[] | null;
  /** Full level, attention layers: per head, per row the 16 keys it weighs most, [position, weight] */
  attention?: {
    heads: { head: number; card: number; rows: { keys: [number, number][] }[] }[];
    kv_pages_read: number;
  } | null;
  /** Full level, Gated DeltaNet layers: how much each head's state changed */
  state?: { delta_norm: number[] } | null;
}

export interface TraceScores {
  row: number;
  /** [token_id, text, logit] × 64, highest first */
  top: [number, string, number][];
  /** How many of top top-p kept */
  kept: number;
  /** Index into top of the token the engine drew, null for a row that was not sampled */
  pick: number | null;
  /** Index into top of the drafter's guess for the next row, if it was among them */
  draft: number | null;
}

/** Request trace step detail: GET /xenithium/v1/requests/{id}/trace/steps/{n} */
export interface TraceStepDetail {
  schema: 'xenithium.trace-step/1';
  step: number;
  level: TraceLevel;
  layers: TraceLayer[];
  scores: TraceScores[];
  /** Full level: first 64 values of each row's embedding */
  embedding: number[][] | null;
  kernels: { card: number; kernels: TraceKernel[] }[];
  /** Card-wide, null where the counters are not readable */
  busy: ({ card: number; window_ms: number; xve_busy: number; xmx_busy: number } | null)[];
}

/* ---------- console backend: machine, models, server ---------- */

export interface Card {
  index: number;
  name: string;
  short: string;
  pci: string;
  vram_gib: number;
  usable_gib: number;
  read_gb_s: number;
  power_cap_w: number | null;
}

export interface Machine {
  hostname: string;
  cards: Card[];
  ram_gib: number;
  engine: { version: string; commit: string };
}

export interface Model {
  id: string;
  arch: string;
  path: string;
  settings_file: string;
  weights_id: string | null;
  size_gb: number;
  max_context_tokens: number;
  cards: number;
  servable: boolean;
  reason: string | null;
}

export type ServerState =
  'stopped' | 'loading' | 'warming' | 'serving' | 'draining' | 'restarting' | 'stopping';

export interface ServerInfo {
  state: ServerState;
  model_id: string | null;
  pid: number | null;
  url: string | null;
  started_at_ms: number | null;
  restart_pending: boolean;
  pending_changes: number;
  preset: { label: string; id: string | null; exact: boolean } | null;
  load: {
    stage: string;
    done_gb: number;
    total_gb: number;
    eta_s: number | null;
    last_load_s: number | null;
  } | null;
  /** The job that holds the server ("benchmark", "lab experiment"): stop and restart wait for it */
  busy: string | null;
  error: { at_ms: number; message: string; log_line: string | null } | null;
}

export interface PowerNow {
  t_ms: number;
  /** null when the boards' energy counters are not readable (boards_reason says why) */
  boards_w: number | null;
  host_w: number | null;
  host_source: 'rapl' | 'estimate';
  /** null for a card whose counter is not readable */
  cards_w: (number | null)[];
  energy_today_kwh: number;
  /** By the method in use */
  method: CostMethod;
  cost_today: number;
  cost_projected: number | null;
  /** Electricity, whatever the method */
  energy_cost_today: number;
  energy_cost_projected: number | null;
  currency: Currency;
  daily_budget: number | null;
  requests_today: number;
}

export interface ConsoleAlert {
  id: string;
  active: boolean;
  level: AlertLevel;
  code: string;
  title: string;
  text: string;
  setting: string | null;
  at_ms: number;
  source: 'console';
}

export interface Activity {
  at_ms: number;
  level: 'ok' | 'info' | AlertLevel;
  text: string;
}

export interface HistoryPoint {
  t_ms: number;
  gen_tok_s: number;
  step_ms_p50: number | null;
  decode_floor_ms: number | null;
  running: number;
  loop_s: LoopSeconds;
}

export interface Bands {
  model_id: string;
  run_id: number | null;
  bands: { streams: number; low_ratio: number; high_ratio: number }[];
}

/* ---------- console backend: settings and plan ---------- */

export type SettingType = 'int' | 'float' | 'bool' | 'enum' | 'path' | 'text';

export interface SettingDef {
  key: string;
  name: string;
  group: string;
  type: SettingType;
  unit: string | null;
  values: string[];
  custom: boolean;
  /** The values are folders found on the machine (with their size in `labels`): a list to choose from, and a way to name another */
  folder_list: boolean;
  min: number | null;
  max: number | null;
  default: string;
  help: string;
  gives: string;
  takes: string;
  output: string;
  memory: string;
  inexact_values: string[];
  /** How single values read in a list: {"all": "all 512"} */
  labels: Record<string, string>;
  /** How any other number reads, with {} for it: "on, {} GiB host RAM" */
  format: string | null;
  /** What the console needs to find, whatever its key is called */
  role: 'power_cap' | null;
  relevant: boolean;
  irrelevant_reason: string | null;
  depends_on_checkpoint: boolean;
  in_plan: boolean;
  restart: boolean;
}

export interface Catalogue {
  groups: string[];
  settings: SettingDef[];
  aliases: Record<string, string>;
  removed: Record<string, string>;
}

export type SettingValues = Record<string, string>;

export interface SavedSettings {
  model_id: string;
  file: string;
  version: number;
  saved_at_ms: number;
  values: SettingValues;
  preset: { id: string | null; name: string; applied: { ticked: number; total: number } | null } | null;
}

export type PlanPartId =
  'weights' | 'drafter' | 'buffers' | 'kv_pool' | 'prefix_staging' | 'lent' | 'reserve' | 'other';

export interface PlanPart {
  id: PlanPartId;
  label: string;
  gib: number;
}

export interface PlanProblem {
  level: 'error' | 'warning';
  setting: string | null;
  text: string;
  fixes: { label: string; key: string; value: string }[];
}

/** A MoE model's routed experts in the plan: hot ones in VRAM (each split over the cards), cold ones in pinned host RAM. */
export interface PlanExperts {
  /** Over all MoE layers */
  total: number;
  moe_layers: number;
  /** In VRAM with these values */
  hot: number;
  /** The most the VRAM left holds: what auto places */
  hot_most: number;
  /** XEN_HOT's count, or null for auto */
  hot_asked: number | null;
  /** One hot expert's VRAM on each card */
  card_mib_each: number;
  /** One cold expert's pinned host RAM (every card's share) */
  host_mib_each: number;
  /** The hot experts' VRAM on each card */
  hot_gib: number;
  /** The cold experts' pinned host RAM */
  cold_gib: number;
  /** The most cold experts the host RAM can pin, or null when its size is unknown */
  cold_most: number | null;
  /** Cold experts the KV pool's VRAM holds while it is empty: what KV lending can lend back */
  pool_holds: number;
}

export interface Plan {
  loads: boolean;
  cards: { index: number; usable_gib: number; free_gib: number; parts: PlanPart[] }[];
  kv: { pool_tokens: number; per_card_gib: number; contexts: number };
  host: { pinned_gib: number; free_gib: number; prefix_cache_gib: number };
  /** null for a dense model and a plan the server refused */
  experts: PlanExperts | null;
  problems: PlanProblem[];
  command: string;
}

export interface PlanRequest {
  model_id: string;
  values: SettingValues;
  variants?: { key: string; values: string[] };
}

export interface PlanResponse {
  plan: Plan;
  variants: { value: string; plan: Plan }[];
}

/* ---------- console backend: presets ---------- */

export interface PresetResults {
  corpus: string;
  run_id: number | null;
  tokens_per_step: number | null;
  streams: { streams: number; all_tok_s: number }[];
}

export interface PresetMachine {
  cards: number;
  gpu: string;
  vram_gib?: number | null;
}

/** The exported file. Only model and settings are required on import. */
export interface PresetFile {
  format: 'xenithium.preset/1';
  name: string;
  model: { id: string; arch?: string | null; weights_id?: string | null };
  machine?: PresetMachine | null;
  engine?: { version?: string | null; commit?: string | null } | null;
  settings: SettingValues;
  results?: PresetResults | null;
}

export type PresetSource = 'builtin' | 'user' | 'bench' | 'import';

export interface Preset {
  id: string;
  source: PresetSource;
  name: string;
  description: string | null;
  tag: string | null;
  file_name: string | null;
  saved_at_ms: number | null;
  run_id: number | null;
  hidden: boolean;
  foreign_model: string | null;
  model: { id: string; arch?: string | null; weights_id?: string | null } | null;
  machine: PresetMachine | null;
  engine: { version?: string | null; commit?: string | null } | null;
  settings: SettingValues;
  results: PresetResults | null;
}

/* ---------- console backend: power ---------- */

export type Currency = 'USD' | 'EUR' | 'AZN';

/** Electricity measured on the machine, or (opt-in) the operator's own price list. */
export type CostMethod = 'energy' | 'tokens';

/** Prices per 1M tokens, as API price lists write them. No cached price means cached input costs as input. */
export interface ListPrices {
  input: number | null;
  input_cached: number | null;
  output: number | null;
}

export interface Tariff {
  price_per_kwh: number;
  currency: Currency;
  daily_budget: number | null;
  off_peak: { enabled: boolean; price_per_kwh: number; from: string; to: string };
  include_host: boolean;
  host_estimate_w: number;
  method: CostMethod;
  token_prices: ListPrices;
}

export interface PowerQuarter {
  index: number;
  start_ms: number;
  projected: boolean;
  prefill_w: number;
  restore_w: number;
  decode_w: number;
  idle_w: number;
  host_w: number;
  price_per_kwh: number;
}

export interface TokenPrices {
  prompt_read: number | null;
  prompt_cached: number | null;
  output: number | null;
}

export interface PowerToday {
  day_start_ms: number;
  now_ms: number;
  currency: Currency;
  /** null when the boards' energy counters are not readable */
  boards_w: number | null;
  host_w: number | null;
  host_source: 'rapl' | 'estimate';
  energy_kwh: number;
  /** The method in use: 'energy' while the token prices are incomplete */
  method: CostMethod;
  cost: number;
  cost_projected: number | null;
  energy_cost: number;
  energy_cost_projected: number | null;
  /** Today's tokens at the operator's prices, when they are complete */
  token_cost: { input: number; input_cached: number; output: number; total: number } | null;
  requests: number;
  energy_split_kwh: { prefill: number; restore: number; decode: number; idle: number; host: number };
  idle_cost: number;
  prices_per_1m: TokenPrices;
  tokens: { prompt_read: number; prompt_cached: number; output: number };
  cache_saved: { cost: number; energy_kwh: number };
  quarters: PowerQuarter[];
  cards: {
    index: number;
    now_w: number | null;
    cap_w: number | null;
    today_kwh: number | null;
    temp_c: number | null;
    counter_ok: boolean;
  }[];
  clients: {
    client: string;
    requests: number;
    prompt_read: number;
    prompt_cached: number;
    output: number;
    cost: number;
    energy_cost: number;
  }[];
}

/** One day in the calendar. Local date. */
export interface PowerDay {
  date: string;
  energy_kwh: number;
  /** By the method in use now: electricity as it was paid, or the tokens at today's price list */
  cost: number;
  energy_cost: number;
  token_cost: number | null;
  requests: number;
  /** False when the console did not run all day */
  complete: boolean;
}

export interface PowerDays {
  today: string;
  /** The first day in the energy log */
  first_date: string | null;
  currency: Currency;
  method: CostMethod;
  days: PowerDay[];
}

export type PowerDayDetail = PowerDay &
  Pick<
    PowerToday,
    | 'day_start_ms'
    | 'currency'
    | 'method'
    | 'energy_split_kwh'
    | 'idle_cost'
    | 'tokens'
    | 'quarters'
    | 'clients'
  >;

export interface PowerHour {
  points: { t_ms: number; boards_w: number | null; host_w: number | null }[];
}

/* ---------- console backend: logs ---------- */

export interface LogLine {
  id: number;
  at_ms: number;
  level: 'info' | 'ok' | AlertLevel;
  source: 'server' | 'console' | 'bench' | 'requests';
  text: string;
}

/* ---------- console backend: benchmarks ---------- */

export interface BenchResults {
  /**
   * Per stream count: all_tok_s = every token over the wall time (end to end, prompt reading included; null when the
   * sweep did not run that count), per_stream_tok_s = the median request's own decode rate, decode_tok_s = the server's
   * tokens per second of its decode steps (null without its counters, or in runs made before it was recorded).
   */
  streams: {
    streams: number;
    all_tok_s: number | null;
    per_stream_tok_s: number;
    decode_tok_s?: number | null;
  }[];
  tokens_per_step: number | null;
  accepted_per_step: number | null;
  ttft_p95_s: number | null;
  energy_cost_per_1m_output: number | null;
}

export interface BenchRun {
  id: number;
  name: string;
  preset: string | null;
  imported: boolean;
  file_name: string | null;
  model: { id: string; weights_id: string | null };
  corpus: { id: string; name: string; size: string; hash: string };
  /** How it was measured; null for runs that do not say */
  bench: BenchUsed | null;
  machine: { cards: number; gpu: string; power_cap_w: number | null };
  engine: { version: string | null; commit: string | null };
  settings_hash: string | null;
  settings: SettingValues;
  finished_at_ms: number | null;
  exact: boolean;
  results: BenchResults;
}

/** A run's benchmark preset as it ran. */
export interface BenchUsed {
  name: string;
  /** The documents' lengths; null when it sent the bench's own short prompts */
  prompt_tokens: number | null;
  output_tokens: number | null;
  /** The simple form's repeats; null for chosen scenarios */
  repeats: number | null;
  /** Each phase: its scenario, title and the parameters it set. Absent in runs recorded before steps existed */
  steps?: BenchPhaseStep[];
}

export interface BenchParamOption {
  key: string;
  default: string;
  about: string;
  /** What the value takes, as its default is written: "2", "1,4,8", or a word */
  form: 'number' | 'numbers' | 'text';
  /** A number (or a list of numbers) that counts things: whole numbers only. False for a rate, a duration, text */
  whole: boolean;
}

export interface BenchScenarioOption {
  id: string;
  title: string;
  about: string;
  params: BenchParamOption[];
}

/** One scenario of a run with the parameters it changes; the others keep their defaults. */
export interface BenchStep {
  scenario: string;
  params: Record<string, string>;
}

/** A phase of a run: its step and the name its progress shows. */
export interface BenchPhaseStep extends BenchStep {
  title: string;
}

export interface BenchSuiteOption {
  id: string;
  about: string;
  /** About how long it takes on the machine the bench was written on */
  minutes: number;
  steps: BenchStep[];
}

export interface BenchOptions {
  corpora: { id: string; name: string; hash: string }[];
  scenarios: BenchScenarioOption[];
  suites: BenchSuiteOption[];
}

/** What a benchmark measures. Settings presets say how the server runs; this says what is asked of it. */
export type BenchSpec = SimpleBenchSpec | ScenarioBenchSpec;

/** Decode, the concurrency sweep at these stream counts, prefill and decode at these depths. */
export interface SimpleBenchSpec {
  corpus_id: string;
  streams: number[];
  prompt_tokens: number;
  output_tokens: number;
  /** Prompt lengths for prefill and decode at depth; empty leaves both out */
  depths_tokens: number[];
  repeats: number;
}

/** The bench's scenarios in order. Without prompt_tokens and output_tokens the short prompts are the bench's own. */
export interface ScenarioBenchSpec {
  corpus_id: string;
  steps: BenchStep[];
  prompt_tokens?: number;
  output_tokens?: number;
}

/** The time a spec takes, over the steps that have a model; the scenarios without one are listed. */
export interface BenchEstimate {
  minutes: number;
  unestimated: string[];
  /** Why it cannot run on the model asked about; null when it can. Absent without a model */
  cannot_run?: string | null;
  /** The most requests any phase has in flight at once: more than the settings' slots would queue */
  peak_streams: number;
}

/** The estimate endpoint's answer: also the phases the spec runs (a simple spec's as scenario steps). */
export interface BenchEstimateAnswer extends BenchEstimate {
  steps: BenchPhaseStep[];
}

export interface BenchPreset extends Omit<BenchEstimate, 'minutes'> {
  id: string;
  source: 'builtin' | 'user';
  name: string;
  spec: BenchSpec;
  minutes: number | null;
}

export interface JobProgress {
  state: 'queued' | 'running' | 'done' | 'failed' | 'cancelled';
  phase: string;
  done: number;
  total: number;
  eta_s: number | null;
}

export interface BenchProgress extends JobProgress {
  run_id: number;
}

export interface LabProgress extends JobProgress {
  experiment_id: string;
}

/* ---------- console backend: lab ---------- */

export interface LabQualityRow {
  measure: string;
  reference: string;
  baseline: string;
  candidate: string;
  limit: { text: string; level: 'ok' | 'warn' | 'error' } | null;
}

export interface LabExperiment {
  id: string;
  model_id: string;
  name: string;
  key: string;
  baseline: string;
  candidate: string;
  reference: string | null;
  corpus: string;
  state: JobProgress['state'];
  minutes: number | null;
  finished_at_ms: number | null;
  verdict: {
    exactness: 'identical' | 'within_limits' | 'over_limits';
    prompts_verified: number | null;
    title: string;
    text: string;
    headline: { label: string; value: string; note: string }[];
  } | null;
  by_context: {
    contexts_tokens: number[];
    baseline_tok_s: number[];
    candidate_tok_s: number[];
    note: string;
  } | null;
  acceptance: { positions: number[]; baseline: (number | null)[]; candidate: (number | null)[] } | null;
  step: {
    baseline_ms: number;
    candidate_ms: number;
    baseline_tokens_per_step: number;
    candidate_tokens_per_step: number;
  } | null;
  quality: LabQualityRow[];
  diverged: { prompt: string; baseline: string; candidate: string }[];
}

export interface LabOptions {
  dimensions: { key: string; name: string; values: string[]; reference: string | null }[];
  corpora: { id: string; name: string }[];
}

/* ---------- console backend: the console itself ---------- */

export interface Access {
  /** Where the console listens: "127.0.0.1:8800" */
  bind: string;
  loopback_only: boolean;
  auth: 'off' | 'token';
  /**
   * Who decided: nobody yet, this screen (a hash in console.json), config/console.env, or XEN_CONSOLE_TOKEN /
   * XEN_CONSOLE_AUTH exported in the shell (the only one this screen cannot change)
   */
  source: 'default' | 'console' | 'file' | 'environment';
  can_change: boolean;
  cannot_change_reason: string | null;
  signed_in: boolean;
  /** The file a token set here is written to ("~/xenithium-beta/config/console.env"); null: kept as a hash */
  token_file: string | null;
  changed_at_ms: number | null;
}

/** A client's key for the server. The key itself is never sent back. */
export interface ApiKey {
  id: string;
  name: string;
  /** Its start, to tell keys apart: "xen-7Qf2…" */
  hint: string;
  enabled: boolean;
  created_at_ms: number;
  last_used_at_ms: number | null;
  requests_today: number;
  cost_today: number | null;
}

export interface ServerKeys {
  /** Whether this server version checks keys at all */
  supported: boolean;
  unsupported_reason: string | null;
  can_change: boolean;
  cannot_change_reason: string | null;
  /** Requests without a key are refused */
  require: boolean;
  keys: ApiKey[];
  /** XEN_ADMIN_TOKEN: the console's own, made by it; never sent to a browser */
  admin: {
    /** made by the console, or XEN_ADMIN_TOKEN in config/console.env or the environment */
    source: 'console' | 'environment';
    /** Whether Regenerate may be used here */
    can_change: boolean;
    cannot_change_reason: string | null;
    changed_at_ms: number | null;
    /** The running server was started with another one */
    restart_needed: boolean;
  };
}

export interface StorageItem {
  id: string;
  what: string;
  path: string;
  written_by: 'console' | 'engine' | 'operator';
  exists: boolean;
  bytes: number | null;
}
