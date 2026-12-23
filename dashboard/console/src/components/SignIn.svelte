<!-- Changed by khr0za. -->
<script lang="ts">
  import { errorText } from '../lib/api/http.ts';
  import { getApp } from '../lib/state/app.svelte.ts';
  import Alert from './Alert.svelte';

  const app = getApp();
  let token = $state('');
  let error = $state<string | null>(null);
  let busy = $state(false);

  async function submit(e: SubmitEvent): Promise<void> {
    e.preventDefault();
    busy = true;
    error = null;
    try {
      await app.signIn(token);
    } catch (err) {
      error = errorText(err);
    } finally {
      busy = false;
    }
  }
</script>

<main>
  <form class="card" onsubmit={submit}>
    <div class="logo">
      <img src="./brand/blueshift-mark.svg" width="40" height="40" alt="" />
      <span>Blueshift</span>
    </div>
    <h1>Sign in</h1>
    <p class="sub">
      This console asks for its sign-in token. On the machine that runs it,
      <span class="mono">scripts/console.sh token</span> prints it; it is
      <span class="mono">XEN_CONSOLE_TOKEN</span> in <span class="mono">config/console.env</span>. Lost it?
      Put a new one there and run <span class="mono">scripts/console.sh restart</span>.
    </p>
    {#if error}<Alert level="error" title="Not signed in" text={error} />{/if}
    <label class="field">
      Console sign-in token
      <input class="inp mono" type="password" autocomplete="current-password" bind:value={token} required />
    </label>
    <button type="submit" class="btn primary" disabled={busy || token === ''}>Sign in</button>
  </form>
</main>

<style>
  main {
    min-height: 100vh;
    display: grid;
    place-items: center;
    padding: 24px;
  }
  form {
    width: 100%;
    max-width: 420px;
    padding: 24px;
    display: flex;
    flex-direction: column;
    gap: 14px;
  }
  .logo {
    display: flex;
    align-items: center;
    gap: 10px;
    font-weight: 640;
    font-stretch: 125%;
    font-size: 24px;
    letter-spacing: -0.012em;
  }
  .btn {
    justify-content: center;
  }
</style>
