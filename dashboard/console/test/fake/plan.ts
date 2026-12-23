// Changed by khr0za.
/** A stand-in for `blueshift-server --plan`: the reference memory model, not the engine's. */
import type { Plan, PlanExperts, PlanPart, PlanProblem, SettingValues } from '../../src/lib/api/types.ts';
import { catalogue, FLASH, models } from './data.ts';

const GIB = 1024 ** 3;

const int = (n: number) => Math.round(n).toLocaleString('en-US');

/** The answer to values the server refuses: 200 with a plan that does not load, naming the setting. */
function refusedPlan(setting: string | null, why: string): Plan {
  return {
    loads: false,
    cards: [],
    kv: { pool_tokens: 0, per_card_gib: 0, contexts: 0 },
    host: { pinned_gib: 0, free_gib: 0, prefix_cache_gib: 0 },
    experts: null,
    problems: [{ level: 'error', setting, text: `Will not load: ${why}`, fixes: [] }],
    command: '',
  };
}

export function fakePlan(modelId: string, values: SettingValues): Plan {
  const flash = modelId === FLASH;
  const cat = catalogue(modelId);
  const v = (key: string) => values[key] ?? cat.settings.find((s) => s.key === key)?.default ?? '';
  // The server refuses some values before it plans: the plan does not load, has no cards and says why.
  if (!flash && v('XEN_DRAFTER') === 'MTP')
    return refusedPlan('XEN_DRAFTER', '--drafter MTP: this checkpoint has no MTP layer');
  const n = (key: string, fallback: number) => {
    const x = Number(v(key).replace(/[,_]/g, ''));
    return Number.isFinite(x) ? x : fallback;
  };
  const cards = n('XEN_TP', flash ? 4 : 2);
  const slots = n('XEN_SLOTS', 4);
  const context = n('XEN_MAX_CONTEXT', 262144);
  const chunk = n('XEN_PREFILL_CHUNK', 4096);
  const reserve = n('XEN_RESERVE_GIB', 0.5);
  const kv = v('XEN_KV');
  const bytesPerToken =
    (flash ? { bf16: 25088, int8: 12544, 'int8-v4': 9728 } : { bf16: 32768, int8: 16640, 'int8-v4': 12928 })[
      kv as 'bf16'
    ] ?? 12544;

  const spread = (flash ? 4 : 2) / Math.max(1, cards);
  const weights = (flash ? 11.2 : 6.5) * spread;
  const buffers =
    1.98 +
    0.03 * slots +
    ({ 2048: 0, 4096: 0.46, 8192: 1.36 }[chunk] ?? chunk / 8192) +
    (v('XEN_PREFILL_W4') === 'a8' ? 0.18 : 0);
  const drafter = flash
    ? v('XEN_MTP') === ''
      ? 0
      : 0.6
    : ({ MTP: 0.3 + 0.02 * slots, 'DFlash 2': 0.4 + 0.1 * slots }[v('XEN_DRAFTER')] ?? 0.4 + 0.2 * slots);
  const cacheHost = v('XEN_PREFIX_CACHE') === 'off' ? 0 : n('XEN_PREFIX_CACHE', 24);
  const staging = cacheHost > 0 ? 0.5 : 0;

  const usable = 31;
  const room = usable - weights - buffers - drafter - staging - reserve;
  const poolSetting = v('XEN_KV_POOL_TOKENS');
  const auto = poolSetting === 'auto' || poolSetting === '';
  const fits = Math.max(0, Math.floor((room * GIB) / bytesPerToken / 64) * 64);
  const pool = auto ? fits : n('XEN_KV_POOL_TOKENS', fits);
  const perCard = (pool * bytesPerToken) / GIB;
  const free = room - perCard;

  const problems: PlanProblem[] = [];
  // The smallest offered pool that holds one context, when the card has room for it.
  const bigger = [524288, 1048576].find((t) => t >= context && (t * bytesPerToken) / GIB <= room);
  const fixes = [
    ...(bigger && pool < context
      ? [{ label: `KV pool ${int(bigger)}`, key: 'XEN_KV_POOL_TOKENS', value: String(bigger) }]
      : []),
    { label: 'Lower max context', key: 'XEN_MAX_CONTEXT', value: '131072' },
    { label: 'KV precision int8-v4', key: 'XEN_KV', value: 'int8-v4' },
    { label: 'Fewer streams', key: 'XEN_SLOTS', value: '4' },
  ].filter((f) => v(f.key) !== f.value);
  let loads = true;
  if (free < -0.005) {
    loads = false;
    problems.push({
      level: 'error',
      setting: 'XEN_KV_POOL_TOKENS',
      text: `Will not load: needs ${(-free).toFixed(1)} GiB more than card 0 has free.`,
      fixes,
    });
  } else if (pool < context) {
    loads = false;
    const need = (context * bytesPerToken) / GIB;
    problems.push({
      level: 'error',
      setting: auto ? 'XEN_MAX_CONTEXT' : 'XEN_KV_POOL_TOKENS',
      text: `Will not load: the KV pool cannot hold one ${int(context)}-token context (needs ${need.toFixed(1)} GiB, ${perCard.toFixed(1)} GiB in the pool).`,
      fixes,
    });
  }
  const pinned = cacheHost + 2.4;
  const hostFree = 118;
  if (pinned > hostFree) {
    loads = false;
    problems.push({
      level: 'error',
      setting: 'XEN_PREFIX_CACHE',
      text: `Will not load: the prefix cache needs ${pinned.toFixed(1)} GiB of host RAM, ${hostFree.toFixed(1)} GiB is free.`,
      fixes: [{ label: 'Prefix cache 24 GiB', key: 'XEN_PREFIX_CACHE', value: '24' }],
    });
  }
  if (!flash && kv === 'int8-v4' && v('XEN_DRAFTER_TREE') !== '0')
    problems.push({
      level: 'warning',
      setting: 'XEN_DRAFTER_TREE',
      text: 'Draft trees need an int8 or bf16 KV cache, so this server will draft chains.',
      fixes: [{ label: 'Draft tree 0', key: 'XEN_DRAFTER_TREE', value: '0' }],
    });

  const parts: PlanPart[] = [
    { id: 'weights', label: 'Weights', gib: weights },
    { id: 'drafter', label: flash ? 'MTP drafter' : v('XEN_DRAFTER'), gib: drafter },
    { id: 'buffers', label: 'Buffers and slot state', gib: buffers },
    { id: 'kv_pool', label: 'KV pool', gib: Math.min(perCard, Math.max(0, room)) },
    { id: 'prefix_staging', label: 'Prefix staging', gib: staging },
    { id: 'lent', label: 'Lent', gib: 0 },
    { id: 'reserve', label: 'Kept free', gib: reserve },
  ];
  const path = models.find((m) => m.id === modelId)?.path ?? modelId;
  const hotAsked = n('XEN_HOT', 0);
  const addr = v('XEN_ADDR');
  const command = [
    `blueshift-server --model ${path} --tp ${cards} --slots ${slots} --context ${context}`,
    auto ? '' : `--kv-pool-tokens ${pool}`,
    `--kv ${kv}`,
    flash && drafter > 0 ? `--mtp ~/models/qwen38-w4a16/runtime/mtp-int4-g32` : '',
    `--prefill-chunk ${chunk}`,
    cacheHost > 0 ? `--prefix-cache ${cacheHost}` : '',
    `--port ${addr.split(':').pop() ?? '8000'}`,
  ]
    .filter((x) => x !== '')
    .join(' ');

  return {
    loads,
    cards: Array.from({ length: cards }, (_, index) => ({
      index,
      usable_gib: usable,
      free_gib: Math.max(0, free),
      parts,
    })),
    kv: { pool_tokens: pool, per_card_gib: perCard, contexts: pool / context },
    host: { pinned_gib: pinned, free_gib: hostFree, prefix_cache_gib: cacheHost },
    experts: flash ? fakeExperts(cards, hotAsked > 0 ? hotAsked : null, hostFree - pinned, perCard) : null,
    problems,
    command,
  };
}

/** The fake MoE: 48 layers of 512 experts, 4.68 MiB each, split over the cards. Four cards hold every expert, fewer
 * hold three quarters; a hot count asked for below that is kept. */
const FAKE_EXPERTS = 48 * 512;
const FAKE_EXPERT_MIB = 4.68;
const FAKE_HOT_SHARE_BELOW_FOUR_CARDS = 0.75;

function fakeExperts(cards: number, asked: number | null, hostRoomGib: number, poolGib: number): PlanExperts {
  const cardMib = FAKE_EXPERT_MIB / Math.max(1, cards);
  const most = cards >= 4 ? FAKE_EXPERTS : Math.round(FAKE_EXPERTS * FAKE_HOT_SHARE_BELOW_FOUR_CARDS);
  const hot = asked === null ? most : Math.min(asked, most);
  const cold = FAKE_EXPERTS - hot;
  return {
    total: FAKE_EXPERTS,
    moe_layers: 48,
    hot,
    hot_most: most,
    hot_asked: asked,
    card_mib_each: cardMib,
    host_mib_each: FAKE_EXPERT_MIB,
    hot_gib: (hot * cardMib) / 1024,
    cold_gib: (cold * FAKE_EXPERT_MIB) / 1024,
    cold_most: Math.min(FAKE_EXPERTS, Math.floor((hostRoomGib * 1024) / FAKE_EXPERT_MIB)),
    pool_holds: Math.min(cold, Math.floor((poolGib * 1024) / cardMib)),
  };
}
