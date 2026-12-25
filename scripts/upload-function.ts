import { execFileSync } from 'node:child_process';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { setTimeout as wait } from 'node:timers/promises';
import { fileURLToPath } from 'node:url';
import { build } from 'vite';
import { FUNCTION } from '../src/data/appwrite.ts';
import { askKey, hasKey, Refused, request } from './appwrite-api.ts';

/**
 * Uploads functions/community to Appwrite, and creates it there the first time.
 *
 *   npm run function              Uploads it, and checks that it answers
 *   npm run function -- --check   Only checks that it answers
 *
 * It asks for an API key, which is not shown or saved. The key needs functions.read and functions.write,
 * and also every scope in SETTINGS: a key cannot give the function more than it has.
 */

const SETTINGS = {
    name: 'Community',
    runtime: 'node-24',
    // Visitors without an account count as views. What needs an account checks it
    execute: ['any'],
    events: [],
    schedule: '',
    timeout: 30,
    enabled: true,
    logging: true,
    entrypoint: 'main.js',
    commands: '',
    // What the function can do with the key that Appwrite gives it in every call
    scopes: ['rows.read', 'rows.write', 'files.read', 'files.write']
};
const path = `/functions/${FUNCTION}`;

/** One file with everything, so Appwrite has nothing to install. */
async function pack(): Promise<Blob> {
    const folder = mkdtempSync(join(tmpdir(), 'shaderhub-function-'));
    try {
        const outDir = join(folder, 'code');
        await build({
            configFile: false,
            publicDir: false,
            logLevel: 'warn',
            build: { ssr: fileURLToPath(new URL('../functions/community/main.ts', import.meta.url)), outDir, emptyOutDir: true, target: 'node24', rolldownOptions: { output: { entryFileNames: 'main.js' } } }
        });
        writeFileSync(join(outDir, 'package.json'), JSON.stringify({ name: 'community', type: 'module', main: 'main.js' }));
        const archive = join(folder, 'code.tar.gz');
        // Without this, macOS adds files of its own
        execFileSync('tar', ['-czf', archive, '-C', outDir, '.'], { env: { ...process.env, COPYFILE_DISABLE: '1' } });
        return new Blob([readFileSync(archive)], { type: 'application/gzip' });
    } finally {
        rmSync(folder, { recursive: true });
    }
}

async function configure() {
    try {
        await request('GET', path);
    } catch (error) {
        if (!(error instanceof Refused) || error.status !== 404) throw error;
        await request('POST', '/functions', { body: { functionId: FUNCTION, ...SETTINGS } });
        return console.log('  Created');
    }
    await request('PUT', path, { body: SETTINGS });
    console.log('  It was already there: its settings are up to date');
}

async function upload(code: Blob) {
    const form = new FormData();
    form.set('entrypoint', SETTINGS.entrypoint);
    form.set('activate', 'true');
    form.set('code', code, 'code.tar.gz');
    const { $id } = await request<{ $id: string }>('POST', `${path}/deployments`, { body: form });
    console.log(`  Uploaded, ${(code.size / 1024).toFixed(1)} KB`);
    for (let last = ''; ; await wait(2000)) {
        const { status, buildLogs } = await request<{ status: string; buildLogs?: string }>('GET', `${path}/deployments/${$id}`);
        if (status !== last) console.log(`  ${status}`);
        last = status;
        // It is ready a moment before it is the one that answers
        if (status === 'ready' && (await request<{ deploymentId: string }>('GET', path)).deploymentId === $id) return;
        if (status === 'failed' || status === 'canceled') throw new Error(`Appwrite could not prepare it\n${buildLogs ?? ''}`);
    }
}

/** Asks for a shader that does not exist, as someone without an account. To know that, it has to read the tables. */
async function check() {
    console.log('\nWithout an account:');
    for (const label of ['first call', 'second call']) {
        const start = performance.now();
        const { responseStatusCode, responseBody } = await request<{ responseStatusCode: number; responseBody: string }>('POST', `${path}/executions`, {
            anonymous: true,
            body: { body: JSON.stringify({ action: 'view', shaderId: 'none' }) }
        });
        if (responseStatusCode !== 404 || !responseBody.includes('problem')) throw new Error(`It does not answer as it should: ${responseStatusCode} ${responseBody}. Appwrite has the details, in the executions of the function`);
        console.log(`  ${label}: right, in ${((performance.now() - start) / 1000).toFixed(2)} s`);
    }
}

async function main() {
    if (process.argv.includes('--check')) return check();
    const scopes = ['functions.read', 'functions.write', ...SETTINGS.scopes].join(', ');
    await askKey(`API key with ${scopes} (not shown): `);
    if (!hasKey()) throw new Error(`This needs an API key with ${scopes}`);
    console.log('\nPacking');
    const code = await pack();
    await configure();
    await upload(code);
    await check();
}

main().catch((error: unknown) => {
    console.error(`\n${error instanceof Error ? error.message : String(error)}`);
    process.exitCode = 1;
});
