<!-- Changed by khr0za. -->
<script lang="ts">
  /**
   * The scenario form of a benchmark preset: where its steps start from, the short prompts, and the steps as cards
   * of the bench's scenarios with their parameters (the default as placeholder, the bench's own words as the hint).
   */
  import type { BenchScenarioOption, BenchSuiteOption } from '../lib/api/types.ts';
  import * as f from '../lib/format/format.ts';
  import { toStepDraft, withSuite, type ScenarioDraft, type ScenarioField } from '../lib/logic/benchspec.ts';

  interface Props {
    draft: ScenarioDraft;
    scenarios: BenchScenarioOption[];
    suites: BenchSuiteOption[];
    errors: Partial<Record<ScenarioField, string>>;
    /** Per step: what is wrong with each parameter, '' for the step itself */
    stepErrors: Record<string, string>[];
    showAll: boolean;
    /** Replaces the steps with the simple form's fields; resolves to what went wrong, or null */
    fromSimple: () => Promise<string | null>;
  }
  let { draft = $bindable(), scenarios, suites, errors, stepErrors, showAll, fromSimple }: Props = $props();
  const id = $props.id();

  let startError = $state<string | null>(null);
  let adding = $state(false);
  let touched = $state<Partial<Record<ScenarioField, boolean>>>({});
  const error = (field: ScenarioField) => (showAll || touched[field] ? errors[field] : undefined);
  const scenarioOf = (sid: string) => scenarios.find((s) => s.id === sid) ?? null;

  /** "Start from" acts once; the choice goes back to the steps as they now are. */
  async function startFrom(choice: string): Promise<void> {
    startError = null;
    if (choice === 'simple') startError = await fromSimple();
    else {
      const suite = suites.find((s) => `suite:${s.id}` === choice);
      if (suite) draft = withSuite(draft, suite);
    }
  }

  function move(from: number, by: -1 | 1): void {
    const to = from + by;
    const steps = [...draft.steps];
    const [step] = steps.splice(from, 1);
    if (!step || to < 0 || to > steps.length) return;
    steps.splice(to, 0, step);
    draft.steps = steps;
  }

  function remove(at: number): void {
    draft.steps = draft.steps.filter((_, i) => i !== at);
  }

  function add(scenario: BenchScenarioOption): void {
    draft.steps = [...draft.steps, toStepDraft({ scenario: scenario.id, params: {} })];
    adding = false;
  }
</script>

<label class="field">
  Start from
  <select
    class="inp"
    value=""
    onchange={(e) => {
      const choice = e.currentTarget.value;
      e.currentTarget.value = '';
      void startFrom(choice);
    }}
  >
    <option value="">The steps below</option>
    <option value="simple">The simple form's fields</option>
    {#each suites as s (s.id)}
      <option value="suite:{s.id}">Suite {s.id}: {s.about}</option>
    {/each}
  </select>
  <span class="lbl">
    A suite copies its scenarios and the parameters it changes; nothing runs until you run the preset.
  </span>
  {#if startError}<span class="t-error">× {startError}</span>{/if}
</label>

<fieldset class="group">
  <legend class="lbl">Short prompts: what decode, the concurrency sweep and arrivals send</legend>
  <label class="check">
    <input type="radio" name="{id}-prompts" value={false} bind:group={draft.documents} />
    The bench's own prompts, as blueshift-bench sends them
  </label>
  <label class="check">
    <input type="radio" name="{id}-prompts" value={true} bind:group={draft.documents} />
    Documents of the corpus, with replies of a fixed length
  </label>
  {#if draft.documents}
    <div class="two">
      <label class="field">
        Prompt, tokens
        <input
          class="inp num"
          bind:value={draft.prompt}
          aria-invalid={!!error('prompt')}
          onblur={() => (touched.prompt = true)}
        />
        {#if error('prompt')}<span class="t-error">× {error('prompt')}</span>{/if}
      </label>
      <label class="field">
        Reply, tokens
        <input
          class="inp num"
          bind:value={draft.output}
          aria-invalid={!!error('output')}
          onblur={() => (touched.output = true)}
        />
        {#if error('output')}<span class="t-error">× {error('output')}</span>{/if}
      </label>
    </div>
  {/if}
</fieldset>

<ol class="steps" aria-label="Scenarios, in the order they run">
  {#each draft.steps as step, i (step.key)}
    {@const scenario = scenarioOf(step.scenario)}
    {@const wrong = stepErrors[i] ?? {}}
    <li class="card step" aria-label="Step {i + 1}: {step.scenario}">
      <div class="spread">
        <span class="name">
          <b>{i + 1}. {scenario?.title ?? step.scenario}</b>
          <span class="lbl mono">{step.scenario}</span>
        </span>
        <span class="row tools">
          <button
            type="button"
            class="btn small"
            disabled={i === 0}
            aria-label="Move step {i + 1} up"
            onclick={() => move(i, -1)}
          >
            Up
          </button>
          <button
            type="button"
            class="btn small"
            disabled={i === draft.steps.length - 1}
            aria-label="Move step {i + 1} down"
            onclick={() => move(i, 1)}
          >
            Down
          </button>
          <button type="button" class="btn small" aria-label="Remove step {i + 1}" onclick={() => remove(i)}>
            Remove
          </button>
        </span>
      </div>
      {#if scenario}
        <p class="lbl about">{scenario.about}</p>
        <div class="params">
          {#each scenario.params as p (p.key)}
            {@const field = `${id}-${step.key}-${p.key}`}
            <div class="field">
              <label class="mono key" for={field}>{p.key}</label>
              <input
                id={field}
                class="inp num"
                placeholder={p.default}
                bind:value={() => step.values[p.key] ?? '', (v: string) => (step.values[p.key] = v)}
                aria-invalid={!!wrong[p.key]}
                aria-describedby="{field}-about"
              />
              <span class="lbl" id="{field}-about">{p.about}</span>
              {#if wrong[p.key]}<span class="t-error">× {wrong[p.key]}</span>{/if}
            </div>
          {/each}
        </div>
      {:else if wrong['']}
        <span class="t-error">× {wrong['']}</span>
      {/if}
    </li>
  {/each}
</ol>
{#if error('steps')}<span class="t-error">× {error('steps')}</span>{/if}

<div class="group">
  <button type="button" class="btn small add" aria-expanded={adding} onclick={() => (adding = !adding)}>
    Add a scenario
  </button>
  {#if adding}
    <ul class="choices" aria-label="Scenarios of the bench">
      {#each scenarios as s (s.id)}
        <li>
          <button type="button" class="choice" onclick={() => add(s)}>
            <b>{s.title}</b>
            <span class="lbl mono">{s.id} · {f.plural(s.params.length, 'parameter')}</span>
            <span class="lbl">{s.about}</span>
          </button>
        </li>
      {/each}
    </ul>
  {/if}
</div>

<style>
  fieldset {
    border: 0;
    margin: 0;
    padding: 0;
  }
  .group {
    display: flex;
    flex-direction: column;
    gap: 6px;
  }
  .two {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(140px, 1fr));
    gap: 10px;
  }
  .two .inp {
    width: 100%;
  }
  .steps {
    list-style: none;
    margin: 0;
    padding: 0;
    display: flex;
    flex-direction: column;
    gap: 10px;
  }
  .step {
    padding: 12px 14px;
    display: flex;
    flex-direction: column;
    gap: 8px;
    font-size: 13.5px;
  }
  .name {
    display: flex;
    flex-wrap: wrap;
    gap: 4px 10px;
    align-items: baseline;
    min-width: 0;
  }
  .tools {
    gap: 6px;
  }
  .about {
    margin: 0;
    max-width: 75ch;
  }
  .params {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(200px, 1fr));
    gap: 10px 12px;
  }
  .params .inp {
    width: 100%;
  }
  .key {
    color: var(--ink-2);
  }
  .add {
    align-self: flex-start;
  }
  .choices {
    list-style: none;
    margin: 0;
    padding: 0;
    display: flex;
    flex-direction: column;
    gap: 6px;
    max-height: 360px;
    overflow-y: auto;
  }
  .choice {
    font: inherit;
    font-size: 13.5px;
    width: 100%;
    text-align: left;
    display: flex;
    flex-direction: column;
    gap: 2px;
    padding: 9px 12px;
    border: 1px solid var(--line-rule);
    border-radius: 8px;
    background: var(--white);
    color: var(--ink);
    cursor: pointer;
  }
  .choice:hover {
    background: var(--fill-hover);
  }
  .inp {
    color: var(--ink);
  }
</style>
