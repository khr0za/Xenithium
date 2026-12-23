<!-- Changed by khr0za. -->
<script lang="ts">
  import * as f from '../lib/format/format.ts';
  import { totalWatts } from '../lib/logic/cost.ts';
  import { getApp } from '../lib/state/app.svelte.ts';
  import { href } from '../lib/state/route.ts';
  import Icon from './Icon.svelte';

  let { onalerts, onmenu, menuOpen }: { onalerts: () => void; onmenu: () => void; menuOpen: boolean } =
    $props();
  const app = getApp();

  const short = $derived(app.machine?.cards[0]?.short ?? null);
  const cardText = $derived(short && app.cards.length > 0 ? `${app.cards.length} × ${short}` : null);
  const watts = $derived(app.power ? totalWatts(app.power.boards_w, app.power.host_w) : null);
  const worst = $derived(app.alerts[0]?.level ?? null);
  const mac = navigator.platform.startsWith('Mac');
</script>

<header>
  <a class="logo" href={href('serve')} aria-label="Blueshift, go to Serve">
    <img src="./brand/blueshift-mark-small.svg" width="24" height="24" alt="" />
    <span class="word">Blueshift</span>
  </a>
  <div class="server">
    <span class={['badge', app.badge.level]} role="status" aria-label="Server: {app.badge.text}">
      <span aria-hidden="true">{app.badge.icon}</span>
      {app.badge.text}
    </span>
    {#if app.modelId}
      <a class="mono model" href={href('configure', app.modelId)} title="Change the model in Configure">
        {app.modelId}{cardText ? ` · ${cardText}` : ''}
      </a>
    {/if}
    {#if app.preset}
      <span class="badge preset">
        Preset: {app.preset.label}
        <span class="exact">{app.preset.exact ? '· bit-exact' : '· changes output'}</span>
      </span>
    {/if}
  </div>
  <div class="tools">
    {#if app.power}
      <a
        class="btn quiet num power"
        href={href('power')}
        title="Power now, boards{app.power.host_w === null ? '' : ' + host'}, and cost today {app.power
          .method === 'tokens'
          ? 'at your token prices'
          : 'by electricity'}"
      >
        <Icon name="bolt" />{f.watts(watts)} · {f.money(app.power.cost_today, app.power.currency)} today
      </a>
    {/if}
    <button type="button" class="btn search" onclick={() => (app.searchOpen = true)}>
      <span class="row"><Icon name="search" />Search settings</span>
      <kbd class="mono">{mac ? '⌘K' : 'Ctrl K'}</kbd>
    </button>
    <button
      type="button"
      class="btn bell"
      aria-label={app.alerts.length === 0 ? 'No alerts' : f.plural(app.alerts.length, 'alert')}
      onclick={onalerts}
    >
      <Icon name="bell" />
      {#if app.alerts.length > 0}
        <span class={['badge count', worst === 'error' ? 'error' : 'warning']}>{app.alerts.length}</span>
      {/if}
    </button>
    <button type="button" class="btn quiet menu" aria-label="Menu" aria-expanded={menuOpen} onclick={onmenu}>
      <Icon name="menu" size={20} />
    </button>
  </div>
</header>

<style>
  header {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 10px 16px;
    padding: 10px 24px;
    background: var(--white);
    border-bottom: 1px solid var(--line-rule);
  }
  .logo {
    display: flex;
    align-items: center;
    gap: 6px;
    text-decoration: none;
    color: var(--ink);
    min-height: 40px;
  }
  .word {
    font-weight: 640;
    font-stretch: 125%;
    font-size: 17px;
    letter-spacing: -0.012em;
  }
  .server {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px;
    padding-left: 16px;
    border-left: 1px solid var(--line-rule);
  }
  .model {
    font-size: 13px;
    color: var(--ink-2);
    text-decoration: none;
  }
  .model:hover {
    text-decoration: underline;
  }
  .badge {
    transition:
      background-color var(--base) var(--ease),
      color var(--base) var(--ease);
  }
  .exact {
    font-weight: 400;
  }
  .tools {
    margin-left: auto;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px;
  }
  .power {
    font-weight: 500;
  }
  .search {
    color: var(--muted);
    font-weight: 500;
    min-width: 200px;
    justify-content: space-between;
  }
  kbd {
    font-size: 12px;
  }
  .count {
    padding: 0 6px;
  }
  .menu {
    display: none;
    min-width: 44px;
    min-height: 44px;
    justify-content: center;
    padding: 0;
  }
  @media (max-width: 560px) {
    header {
      flex-wrap: nowrap;
      padding: 10px 14px;
      min-height: 64px;
    }
    .server {
      padding: 0;
      border: 0;
      margin-left: auto;
    }
    .model,
    .preset,
    .power,
    .search,
    .bell {
      display: none;
    }
    .tools {
      margin-left: 0;
    }
    .menu {
      display: inline-flex;
    }
  }
</style>
