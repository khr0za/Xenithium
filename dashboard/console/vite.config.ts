// Changed by khr0za.
import { readdirSync, readFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { svelte } from '@sveltejs/vite-plugin-svelte';
import { defineConfig, type Plugin } from 'vite';

/**
 * Build only: writes dist/THIRD-PARTY-NOTICES.txt. MIT and the OFL both require their
 * notices to travel with every copy, and the minifier drops them from the bundle. The
 * package list comes from the modules actually bundled, so it stays current by itself.
 */
function thirdPartyNotices(): Plugin {
  const fontDir = resolve('src/design/fonts');
  const licenceFile = (dir: string) =>
    readdirSync(dir).find((f) => /^(licen[cs]e|copying)(\.(md|txt))?$/i.test(f));
  return {
    name: 'xenithium-third-party-notices',
    apply: 'build',
    generateBundle(_options, bundle) {
      const packages = new Set<string>();
      for (const out of Object.values(bundle)) {
        if (out.type !== 'chunk') continue;
        for (const id of out.moduleIds) {
          const m = id.replace(/\\/g, '/').match(/\/node_modules\/((?:@[^/]+\/)?[^/]+)\//);
          if (m?.[1]) packages.add(m[1]);
        }
      }
      const sections: string[] = [];
      for (const name of [...packages].sort()) {
        const dir = resolve('node_modules', name);
        const pkg = JSON.parse(readFileSync(join(dir, 'package.json'), 'utf8')) as {
          version: string;
          license?: string;
        };
        const file = licenceFile(dir);
        if (!file) this.error(`${name} ships no licence file; add its notice by hand.`);
        const text = readFileSync(join(dir, file), 'utf8').trim();
        sections.push(`${name} ${pkg.version} (${pkg.license ?? 'see below'})\n\n${text}`);
      }
      for (const file of readdirSync(fontDir)
        .filter((f) => f.startsWith('OFL-'))
        .sort()) {
        const font = file.replace(/^OFL-|\.txt$/g, '');
        sections.push(`Font: ${font}\n\n${readFileSync(join(fontDir, file), 'utf8').trim()}`);
      }
      const rule = `\n\n${'='.repeat(72)}\n\n`;
      this.emitFile({
        type: 'asset',
        fileName: 'THIRD-PARTY-NOTICES.txt',
        source: `Blueshift console: third-party software and fonts in this build.${rule}${sections.join(rule)}\n`,
      });
    },
  };
}

/**
 * Development only: answers /api and /engine from the fake, unless XEN_CONSOLE_URL
 * names a running console backend to proxy to. Never part of a build.
 */
function fakeBackend(): Plugin {
  return {
    name: 'xenithium-fake-backend',
    apply: 'serve',
    async configureServer(server) {
      const { createFake } = await import('./test/fake-server.ts');
      const fake = createFake({ scenario: process.env.XEN_FAKE_SCENARIO ?? 'serving' });
      server.middlewares.use((req, res, next) => {
        if (!fake.handle(req, res)) next();
      });
    },
  };
}

const backend = process.env.XEN_CONSOLE_URL;

export default defineConfig({
  base: './',
  plugins: [svelte(), thirdPartyNotices(), ...(backend ? [] : [fakeBackend()])],
  server: backend ? { proxy: { '/api': backend, '/engine': backend } } : {},
  build: { target: 'es2022', assetsInlineLimit: 0, chunkSizeWarningLimit: 700 },
});
