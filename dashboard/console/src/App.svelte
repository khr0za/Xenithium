<!-- Changed by khr0za. -->
<script lang="ts">
  import { onMount, tick } from 'svelte';
  import Alert from './components/Alert.svelte';
  import AlertsPanel from './components/AlertsPanel.svelte';
  import SettingsSearch from './components/SettingsSearch.svelte';
  import SideMenu from './components/SideMenu.svelte';
  import SignIn from './components/SignIn.svelte';
  import TopBar from './components/TopBar.svelte';
  import { AppState, setApp } from './lib/state/app.svelte.ts';
  import { LAB, REQUEST_TRACE } from './lib/features.ts';
  import { samePage, type Screen } from './lib/state/route.ts';
  import Benchmarks from './screens/Benchmarks.svelte';
  import Chat from './screens/Chat.svelte';
  import Configure from './screens/Configure.svelte';
  import Console from './screens/Console.svelte';
  import Keys from './screens/Keys.svelte';
  import Lab from './screens/Lab.svelte';
  import LabTrace from './screens/LabTrace.svelte';
  import Logs from './screens/Logs.svelte';
  import Power from './screens/Power.svelte';
  import Presets from './screens/Presets.svelte';
  import Serve from './screens/Serve.svelte';

  const app = new AppState();
  setApp(app);

  let alertsOpen = $state(false);
  let menuOpen = $state(false);
  let main = $state.raw<HTMLElement | null>(null);

  onMount(() => app.start());

  const SCREEN = {
    configure: Configure,
    presets: Presets,
    serve: Serve,
    power: Power,
    logs: Logs,
    benchmarks: Benchmarks,
    lab: Lab,
    chat: Chat,
    keys: Keys,
    console: Console,
  } as const;
  const TITLE: Record<Screen, string> = {
    configure: 'Configure',
    presets: 'Presets',
    serve: 'Serve',
    power: 'Power and cost',
    logs: 'Logs',
    benchmarks: 'Benchmarks',
    lab: 'Lab',
    chat: 'Chat',
    keys: 'Keys',
    console: 'Console settings',
  };
  /** The same keys as the terminal launcher */
  const DESTINATIONS: Screen[] = ['configure', 'serve', 'benchmarks', 'lab', 'chat'];

  const screen = $derived(app.router.route.screen);
  /** Lab's second tab is a page of its own: #/lab/trace (hidden while REQUEST_TRACE is off: Lab opens) */
  const trace = $derived(REQUEST_TRACE && screen === 'lab' && app.router.route.arg === 'trace');
  const View = $derived(trace ? LabTrace : SCREEN[screen]);
  const title = $derived(trace ? 'Lab · Request trace' : TITLE[screen]);

  function typing(e: KeyboardEvent): boolean {
    const t = e.target;
    return t instanceof HTMLElement && (t.isContentEditable || /^(INPUT|TEXTAREA|SELECT)$/.test(t.tagName));
  }

  function onkeydown(e: KeyboardEvent): void {
    if (app.needsToken || document.querySelector('dialog[open]')) return;
    if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
      e.preventDefault();
      app.searchOpen = true;
      return;
    }
    if (e.metaKey || e.ctrlKey || e.altKey || typing(e)) return;
    if (e.key === '/') {
      e.preventDefault();
      app.searchOpen = true;
    } else if (/^[1-5]$/.test(e.key)) {
      const to = DESTINATIONS[Number(e.key) - 1];
      if (to && (LAB || to !== 'lab')) app.router.go(to);
    }
  }

  function onhashchange(): void {
    const before = app.router.route;
    app.router.onHashChange();
    menuOpen = false;
    // Another model on Configure or Presets keeps the window where it was: scrolling up would make the page jump.
    if (samePage(before, app.router.route)) return;
    window.scrollTo(0, 0);
    // A new page: keyboard and screen reader start at its content, not back in the menu.
    if (app.router.route.screen !== before.screen)
      void tick().then(() => main?.focus({ preventScroll: true }));
  }

  function onbeforeunload(e: BeforeUnloadEvent): void {
    if (app.draft.dirty) e.preventDefault();
  }
</script>

<svelte:window {onkeydown} {onhashchange} {onbeforeunload} />
<svelte:head><title>{title} · Blueshift</title></svelte:head>

{#if app.needsToken}
  <SignIn />
{:else}
  <a
    class="skip"
    href="#main"
    onclick={(e) => {
      e.preventDefault();
      main?.focus();
    }}
  >
    Skip to content
  </a>
  <div class={['shell', screen]}>
    <div class="top">
      <TopBar onalerts={() => (alertsOpen = true)} {menuOpen} onmenu={() => (menuOpen = !menuOpen)} />
    </div>
    <div class="body">
      <SideMenu open={menuOpen} />
      <main id="main" bind:this={main} tabindex="-1" aria-label={title}>
        {#if !app.connected}
          <Alert
            level="error"
            title="The console did not answer"
            text="What you see may be out of date. Check that blueshift-launch is running on the machine. This page reconnects by itself."
            assertive
          />
        {/if}
        {#key screen}
          <div class="screen"><View /></div>
        {/key}
      </main>
    </div>
  </div>
  {#if alertsOpen}<AlertsPanel onclose={() => (alertsOpen = false)} />{/if}
  {#if app.searchOpen}<SettingsSearch />{/if}
{/if}

<style>
  .shell {
    min-height: 100vh;
    display: flex;
    flex-direction: column;
  }
  .body {
    display: flex;
    flex-wrap: wrap;
    align-items: flex-start;
    flex: 1;
  }
  main {
    flex: 999 1 560px;
    min-width: 0;
    padding: 22px 28px 40px;
    display: flex;
    flex-direction: column;
    gap: 18px;
    /* Wide screens use their width; beyond it the content sits in the middle of what is right of the menu. */
    max-width: 1800px;
    margin-inline: auto;
    outline: none;
  }
  .screen {
    display: flex;
    flex-direction: column;
    gap: 18px;
    flex: 1;
    min-width: 0;
  }
  /* A page comes in top to bottom, and so does what loads after it. */
  .screen > :global(:not(dialog, .alert)) {
    animation: appear var(--slow) var(--ease) backwards;
  }
  .screen > :global(:nth-child(2)) {
    animation-delay: 30ms;
  }
  .screen > :global(:nth-child(3)) {
    animation-delay: 60ms;
  }
  .screen > :global(:nth-child(n + 4)) {
    animation-delay: 90ms;
  }
  /* Chat fills the window and scrolls inside, so its newest message and its message box stay in view. */
  .shell.chat {
    height: 100dvh;
    min-height: 480px;
  }
  .chat .body {
    flex-wrap: nowrap;
    align-items: stretch;
    min-height: 0;
  }
  .chat .body > :global(nav) {
    overflow-y: auto;
  }
  .chat main {
    padding-bottom: 22px;
    min-height: 0;
  }
  .chat .screen {
    min-height: 0;
  }
  .skip {
    position: absolute;
    left: -9999px;
  }
  .skip:focus {
    left: 12px;
    top: 12px;
    z-index: 50;
    background: var(--white);
    padding: 8px 12px;
    border-radius: 8px;
  }
  @media (max-width: 800px) {
    main {
      flex-basis: 100%;
    }
  }
  @media (max-width: 800px) {
    /* On a phone, and zoomed in, the chat has its own header, as in the reference. */
    .chat .top {
      display: none;
    }
    .chat .body > :global(nav) {
      display: none;
    }
    .chat main {
      gap: 0;
      padding: 0;
      flex-basis: auto;
    }
    .chat .screen {
      gap: 0;
    }
    .shell.chat {
      min-height: 320px;
    }
  }
  @media (max-width: 560px) {
    main {
      padding: 14px 14px 24px;
      gap: 12px;
    }
    .screen {
      gap: 12px;
    }
    .chat main,
    .chat .screen {
      gap: 0;
      padding: 0;
    }
  }
</style>
