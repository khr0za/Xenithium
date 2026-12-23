// Changed by khr0za.
/**
 * Lab › Request trace, against the fake engine's request trace, devices and model shape (test/fake/trace.ts).
 * Skipped while the app hides it.
 */
import AxeBuilder from '@axe-core/playwright';
import type { Page } from '@playwright/test';
import { REQUEST_TRACE } from '../../src/lib/features.ts';
import { expect, go, settled, test } from './helpers.ts';

test.skip(!REQUEST_TRACE, 'Lab › Request trace is hidden (src/lib/features.ts)');

/** Opens the page with motion off, so every stop is drawn at once. */
async function open(page: Page, hash = '#/lab/trace'): Promise<void> {
  await go(page, hash);
  await page.getByRole('group', { name: 'Speed' }).getByRole('button', { name: 'no motion' }).click();
}

async function generate(page: Page, times = 1): Promise<void> {
  for (let i = 0; i < times; i++) {
    const before = await page.locator('.toks .tk').count();
    await page
      .getByRole('button', { name: /Generate the next words/ })
      .first()
      .click();
    await expect.poll(() => page.locator('.toks .tk').count()).toBeGreaterThan(before);
  }
}

test.describe('Request trace', () => {
  test('starts empty, and Lab has its two tabs', async ({ page }) => {
    await go(page, '#/lab');
    const tabs = page.getByRole('navigation', { name: 'Lab' });
    await expect(tabs.getByRole('link', { name: 'Experiments' })).toHaveAttribute('aria-current', 'page');
    await tabs.getByRole('link', { name: 'Request trace' }).click();
    await expect(page).toHaveTitle('Lab · Request trace · Blueshift');
    await expect(page.locator('main')).toContainText('Trace a request to see it from text to reply.');
  });

  test('traces a prompt and walks the seven stops', async ({ page }) => {
    await open(page);
    await generate(page);
    const main = page.locator('main');
    await expect(main).toContainText('Step 1 of the reply: reading your prompt and choosing the first word');
    await expect(main).toContainText('+20 from memory');
    const stops = page.getByRole('tablist', { name: 'Stops' }).getByRole('tab');
    await expect(stops).toHaveCount(7);
    await expect(stops.first()).toHaveAttribute('aria-selected', 'true');
    await expect(main).toContainText('Your prompt became 10 tokens');

    await page.locator('body').press('ArrowRight');
    await expect(stops.nth(1)).toHaveAttribute('aria-selected', 'true');
    await expect(main).toContainText('2,048 numbers');

    await stops.nth(2).click();
    await expect(main).toContainText('3. Think it through, layer by layer');
    await expect(main).toContainText('Only 12 of the 48 layers look back like this');
    await page.getByRole('button', { name: '2 · Ask specialists' }).click();
    await expect(main).toContainText('Each layer has 512 specialists');

    await stops.nth(3).click();
    await expect(main).toContainText('all 151,936 of them');
    await stops.nth(4).click();
    await expect(main).toContainText(/The engine drew \S+ with a fixed seed/);

    // The cards are drawn from the devices the server reports, not from a table.
    await expect(page.getByRole('complementary', { name: 'On the graphics cards' })).toContainText(
      'Card 4 · Arc Pro B70',
    );
    // Sampling runs on card 1 alone, on as many cores as it has work-groups.
    await expect(page.getByRole('img', { name: '32 cores, 4 working' })).toHaveCount(1);
    await expect(page.getByRole('img', { name: '32 cores, 0 working' })).toHaveCount(3);
  });

  test('a later step reads only its newest word and checks the guesses', async ({ page }) => {
    await open(page);
    await generate(page, 2);
    const main = page.locator('main');
    await expect(main).toContainText('It reads only its newest word');
    await page.getByRole('tab', { name: 'Check the guesses' }).click();
    await expect(main).toContainText(/Before this step, the helper guessed \d words?/);
    await page.getByRole('button', { name: 'Detailed' }).click();
    await expect(main).toContainText('Behind the scenes');
    await expect(main).toContainText('MTP, depth 3');
    await expect(page.getByRole('region', { name: 'Steps' }).locator('tbody tr')).toHaveCount(2);
  });

  test('the full picture follows the keyboard and opens the maths', async ({ page }) => {
    await open(page);
    await generate(page, 2);
    await page.getByRole('group', { name: 'View' }).getByRole('button', { name: 'Full picture' }).click();
    const full = page.getByRole('region', { name: 'Full picture' });
    await expect(full).toContainText('Layer 24 of 48 · full attention + experts');
    await page.locator('body').press('ArrowUp');
    await expect(full).toContainText('Layer 23 of 48 · Gated DeltaNet + experts');
    await page.locator('body').press('ArrowDown');

    await page.locator('body').press('a');
    const maths = page.getByRole('dialog', { name: 'The maths' });
    await expect(maths).toContainText('Attention, layer 24, head 4 of 16');
    await page.locator('body').press('h');
    await expect(maths).toContainText('head 5 of 16');
    await page.keyboard.press('Escape');
    await expect(maths).toBeHidden();

    await page.locator('body').press('p');
    await expect(maths).toContainText('From scores to the next token');
    await expect(maths).toContainText('with seed 41');
    await maths.getByRole('button', { name: 'Explain in plain words' }).click();
    await expect(page.locator('main')).toContainText('5. Pick the next word');

    await page.getByRole('button', { name: 'See this in the full picture' }).click();
    await expect(full).toBeVisible();
    await expect(
      full.getByRole('group', { name: 'Capture level' }).getByRole('button', { name: 'Full' }),
    ).toHaveAttribute('aria-pressed', 'true');
  });

  test('writes the whole reply and exports it', async ({ page }) => {
    await open(page);
    await page.getByRole('button', { name: 'Write the whole reply' }).click();
    await expect(page.getByRole('region', { name: 'The reply so far' })).toContainText(
      '✓ The reply is complete',
    );
    await expect(page.getByRole('button', { name: /Generate the next words/ }).first()).toBeDisabled();
    // Exports are for the technical reader: they come with Detailed.
    await expect(page.getByRole('button', { name: 'Export trace (.json)' })).toHaveCount(0);
    await page.getByRole('button', { name: 'Detailed' }).click();

    const json = page.waitForEvent('download');
    await page.getByRole('button', { name: 'Export trace (.json)' }).click();
    const file = await json;
    expect(file.suggestedFilename()).toMatch(/^trace-chatcmpl-[0-9a-f]+\.json$/);
    const perfetto = page.waitForEvent('download');
    await page.getByRole('button', { name: 'Export for Perfetto' }).click();
    expect((await perfetto).suggestedFilename()).toMatch(/\.perfetto\.json$/);
  });

  test('an example starts a new trace with its own reply', async ({ page }) => {
    await open(page);
    await page.getByLabel('Try an example').selectOption({ label: 'Write a haiku about GPU cores' });
    await expect(page.getByRole('textbox', { name: 'Your prompt' })).toHaveValue(
      'Write a haiku about GPU cores',
    );
    await expect(page.locator('main')).toContainText('Step 1 of the reply');
  });

  test('passes axe in both views', async ({ page }) => {
    await open(page);
    await generate(page, 2);
    const scan = async () => {
      await settled(page);
      const r = await new AxeBuilder({ page })
        .withTags(['wcag2a', 'wcag2aa', 'wcag21a', 'wcag21aa', 'wcag22aa', 'best-practice'])
        .analyze();
      return r.violations.map((v) => `${v.id}: ${v.nodes.map((n) => n.target.join(' ')).join(' | ')}`);
    };
    expect(await scan()).toEqual([]);
    await page.getByRole('button', { name: 'Detailed' }).click();
    await page.getByRole('tab', { name: 'Think it through' }).click();
    expect(await scan()).toEqual([]);
    await page.getByRole('group', { name: 'View' }).getByRole('button', { name: 'Full picture' }).click();
    expect(await scan()).toEqual([]);
  });

  test('has no sideways scroll on a phone', async ({ page }) => {
    await page.setViewportSize({ width: 390, height: 844 });
    await open(page);
    await generate(page);
    const over = await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth);
    expect(over).toBeLessThanOrEqual(0);
  });
});

test.describe('Request trace: what the server allows', () => {
  test.describe('tracing off', () => {
    test.use({ scenario: 'trace-off' });
    test('says so and links to the setting', async ({ page }) => {
      await open(page);
      await page
        .getByRole('button', { name: /Generate the next words/ })
        .first()
        .click();
      const main = page.locator('main');
      await expect(main).toContainText('Tracing is off on this server.');
      await expect(main).toContainText('Request tracing is set to off.');
      await expect(page.getByRole('link', { name: 'Open Request tracing' })).toHaveAttribute(
        'href',
        /#\/configure\/.+setting=XEN_TRACE/,
      );
    });
  });

  test.describe('capped at light', () => {
    test.use({ scenario: 'trace-light' });
    test('traces at light and says what is missing', async ({ page }) => {
      await open(page);
      await generate(page);
      const main = page.locator('main');
      await expect(main).toContainText('Traced at light: the server allows up to light.');
      await expect(main).toContainText('Attention and state are not captured.');
      await page.getByRole('tab', { name: 'Think it through' }).click();
      await expect(main).toContainText('Attention is not captured at the light level.');
      await page.getByRole('group', { name: 'View' }).getByRole('button', { name: 'Full picture' }).click();
      await page.locator('body').press('a');
      await expect(page.getByRole('dialog', { name: 'The maths' })).toContainText(
        'Attention is not captured at the light level.',
      );
    });
  });

  test.describe('no busy counters', () => {
    test.use({ scenario: 'no-counters' });
    test('hides engine use and keeps the times', async ({ page }) => {
      await open(page);
      await generate(page);
      await page.getByRole('button', { name: 'Detailed' }).click();
      await page.getByRole('tab', { name: 'Think it through' }).click();
      const cards = page.getByRole('complementary', { name: 'On the graphics cards' });
      await expect(cards).toContainText(
        'Card busy counters are not readable, so engine use per core is hidden.',
      );
      await expect(cards).toContainText(/This part takes \d+ µs/);
    });
  });

  test.describe('server stopped', () => {
    test.use({ scenario: 'stopped' });
    test('asks to start it', async ({ page }) => {
      await open(page);
      await page
        .getByRole('button', { name: /Generate the next words/ })
        .first()
        .click();
      await expect(page.locator('main')).toContainText('The server is stopped.');
    });
  });

  test("another client's request stays private", async ({ page }) => {
    await open(page, '#/lab/trace?request=chatcmpl-9f2a');
    await expect(page.locator('main')).toContainText(
      'Only requests started from this console, or traced with the admin token, can be opened.',
    );
  });

  test('a trace the ring let go of says so', async ({ page }) => {
    await open(page, '#/lab/trace?request=chatcmpl-0000');
    await expect(page.locator('main')).toContainText('This trace is no longer kept.');
  });

  test.describe('a restart mid-trace', () => {
    test.use({ scenario: 'serving' });
    test('ends the trace where it stands', async ({ page, request }) => {
      await open(page);
      await page
        .getByRole('button', { name: /Generate the next words/ })
        .first()
        .click();
      await expect(page.locator('main')).toContainText('Step 1 of the reply');
      await request.post('/api/server/restart', {
        data: { drain_timeout_s: 120 },
        headers: { 'X-Xenithium-Console': '1' },
      });
      await expect(page.locator('main')).toContainText(/The server restarted at step \d+\./, {
        timeout: 10_000,
      });
      await expect(page.locator('main')).toContainText('The trace stops there.');
    });
  });
});

test('Chat links a traced answer to its trace in Lab', async ({ page }) => {
  await go(page, '#/chat');
  const ask = async (text: string) => {
    await page.getByLabel('Message').fill(text);
    await page.getByRole('button', { name: 'Send' }).click();
  };
  await ask('Why?');
  await expect(page.locator('article').first()).toContainText(/first token/);
  await page.getByLabel('Show how it was generated').check();
  // An answer made without the trace offers to send its prompt again, traced.
  const links = page.getByRole('link', { name: 'Trace this reply in Lab' });
  await expect(links.first()).toHaveAttribute('href', '#/lab/trace?prompt=Why%3F');
  await ask('Again?');
  await expect(page.locator('article').nth(1)).toContainText('41 of 78 words');
  await expect(links.nth(1)).toHaveAttribute('href', /#\/lab\/trace\?request=chatcmpl-/);
  await links.nth(1).click();
  await expect(page.locator('main')).toContainText('Step 1 of the reply');
  await expect(page.getByRole('textbox', { name: 'Your prompt' })).toHaveValue('Again?');
});
