import { writeFileSync, readFileSync } from 'node:fs';
import { createInterface } from 'node:readline';
import { BUCKET, DATABASE, ENDPOINT, PICTURE_PREFIX, PROJECT } from '../src/data/appwrite.ts';
import { BUCKET_PERMISSIONS, collectionPermissions, interactionPermissions, LIBRARY_PERMISSIONS, profilePermissions, shaderPermissions, TABLE_PERMISSIONS } from '../src/data/permissions.ts';

/**
 * Gives everything saved in Appwrite the permissions of src/data/permissions.ts.
 *
 *   npm run permissions                      Shows what would change, and asks before changing it
 *   npm run permissions -- --restore <file>  Goes back to a copy made by this script
 *
 * It asks for an API key, which is not shown or saved. Without one it only looks at what is public.
 * It can run as many times as needed: what is already right is left alone.
 */

type Row = { $id: string; $permissions: string[] } & Record<string, unknown>;
type Table = keyof typeof TABLE_PERMISSIONS;

interface Change {
    group: string;
    method: 'PATCH' | 'PUT';
    path: string;
    /** What the request needs besides the permissions. Appwrite puts the default in what is missing. */
    body: Record<string, unknown>;
    before: { permissions: string[]; security?: boolean };
    after: { permissions: string[]; security?: boolean };
}

const TABLES = Object.keys(TABLE_PERMISSIONS) as Table[];
const table = (name: string) => `/tablesdb/${DATABASE}/tables/${name}`;
const bucket = `/storage/buckets/${BUCKET}`;
const text = (value: unknown) => (typeof value === 'string' ? value : '');

let key = '';

class Refused extends Error {
    status: number;
    constructor(status: number, message: string) {
        super(message);
        this.status = status;
    }
}

async function request<T>(method: string, path: string, { queries = [], body, anonymous = false }: { queries?: object[]; body?: object; anonymous?: boolean } = {}): Promise<T> {
    const search = new URLSearchParams(queries.map((query, i) => [`queries[${i}]`, JSON.stringify(query)]));
    const response = await fetch(`${ENDPOINT}${path}${queries.length ? `?${search}` : ''}`, {
        method,
        headers: { 'X-Appwrite-Project': PROJECT, ...(key && !anonymous && { 'X-Appwrite-Key': key }), ...(body && { 'Content-Type': 'application/json' }) },
        body: body && JSON.stringify(body)
    });
    const answer = (await response.json().catch(() => ({}))) as { message?: string };
    if (!response.ok) throw new Refused(response.status, `${method} ${path}: ${answer.message ?? response.status}`);
    return answer as T;
}

async function list(path: string, field: 'rows' | 'files', anonymous = false): Promise<Row[]> {
    const found: Row[] = [];
    for (;;) {
        const queries = [{ method: 'limit', values: [100] }, { method: 'offset', values: [found.length] }];
        const page = await request<Record<string, Row[]> & { total: number }>('GET', path, { queries, anonymous });
        found.push(...page[field]);
        if (!page[field].length || found.length >= Number(page.total)) return found;
    }
}

const same = (a: string[], b: string[]) => a.length === b.length && a.every((permission) => b.includes(permission));

/** Everything whose permissions are not the ones it should have. Rows go first, so closing the tables never hides something public. */
async function findChanges(): Promise<Change[]> {
    const changes: Change[] = [];
    const rowsOf = async (name: Table) => {
        try {
            return await list(`${table(name)}/rows`, 'rows');
        } catch (error) {
            if (key || !(error instanceof Refused)) throw error;
            console.log(`  ${name}: cannot be read without a key`);
            return [];
        }
    };
    const [shaders, users, interactions, collections, files] = await Promise.all([rowsOf('shaders'), rowsOf('users'), rowsOf('interactions'), rowsOf('collections'), list(`${bucket}/files`, 'files')]);

    const row = (name: Table, group: string, { $id, $permissions }: Row, permissions: string[]) => {
        if (!same($permissions, permissions)) changes.push({ group, method: 'PATCH', path: `${table(name)}/rows/${$id}`, body: {}, before: { permissions: $permissions }, after: { permissions } });
    };

    // The owner is author_id, also for a remix: the shader it comes from is in original_id. The account that created the row does not count,
    // because some were given to their author by hand later.
    // Null means public: the first shaders were saved before there was a choice
    const info = new Map(shaders.map((shader) => [shader.$id, { author: text(shader.author_id), isPublic: shader.public !== false }]));
    for (const shader of shaders) {
        const { author, isPublic } = info.get(shader.$id)!;
        row('shaders', isPublic ? 'public shaders' : 'private shaders', shader, shaderPermissions(author, isPublic));
    }
    for (const profile of users) row('users', profile.public === true ? 'public profiles' : 'private profiles', profile, profilePermissions(text(profile.user_id), profile.public === true));
    for (const interaction of interactions) {
        // What was said about a deleted shader stays with whoever said it
        const shader = info.get(text(interaction.shader_id)) ?? { author: '', isPublic: false };
        row('interactions', shader.isPublic ? 'likes and comments of public shaders' : 'likes and comments of private or deleted shaders', interaction, interactionPermissions(text(interaction.author_id), shader));
    }
    for (const collection of collections) row('collections', 'collections', collection, collectionPermissions(text(collection.author_id)));

    const code = new Map(shaders.map((shader) => [text(shader.file_id), shader.$id]));
    for (const file of files) {
        const name = text(file.name);
        const shader = info.get(code.get(file.$id) ?? (name.startsWith(PICTURE_PREFIX) ? name.slice(PICTURE_PREFIX.length).replace(/\.\w+$/, '') : ''));
        // A picture or some code that no shader uses is not part of the library
        const lost = !shader && (name.startsWith(PICTURE_PREFIX) || name.endsWith('.json'));
        if (lost) {
            console.log(`  A file that no shader uses stays as it is: ${file.$id}`);
            continue;
        }
        const permissions = shader ? shaderPermissions(shader.author, shader.isPublic) : LIBRARY_PERMISSIONS;
        if (same(file.$permissions, permissions)) continue;
        const group = shader ? `code and pictures of ${shader.isPublic ? 'public' : 'private'} shaders` : 'files of the library';
        changes.push({ group, method: 'PUT', path: `${bucket}/files/${file.$id}`, body: { name }, before: { permissions: file.$permissions }, after: { permissions } });
    }
    if (!key) return changes;

    const settings = (group: string, path: string, body: Record<string, unknown>, before: { permissions: string[]; security: boolean }, permissions: string[]) => {
        const after = { permissions, security: true };
        if (!before.security || !same(before.permissions, permissions)) changes.push({ group, method: 'PUT', path, body, before, after });
    };
    for (const name of TABLES) {
        const { $permissions, rowSecurity, name: label, enabled } = await request<Row & { rowSecurity: boolean }>('GET', table(name));
        settings(`table ${name}`, table(name), { name: label, enabled }, { permissions: $permissions, security: rowSecurity }, TABLE_PERMISSIONS[name]);
    }
    const { $id, $createdAt, $updatedAt, $permissions, fileSecurity, totalSize, ...rest } = await request<Row & { fileSecurity: boolean }>('GET', bucket);
    settings('storage', bucket, rest, { permissions: $permissions, security: fileSecurity }, BUCKET_PERMISSIONS);
    return changes;
}

function show(changes: Change[]) {
    const groups = Map.groupBy(changes, ({ group }) => group);
    const list = (permissions: string[]) => [...new Set(permissions.map((permission) => permission.replace(/user:\w+/, 'user:owner')))].sort().join(' ') || 'nothing';
    for (const [group, members] of groups) {
        const kinds = Map.groupBy(members, ({ before, after }) => `    ${list(before.permissions)}${before.security === false ? ' (rows not checked)' : ''}\n    -> ${list(after.permissions)}`);
        console.log(`\n  ${group}: ${members.length}`);
        for (const [kind, { length }] of kinds) console.log(kinds.size > 1 ? `${kind}  (${length})` : kind);
    }
    console.log();
}

async function write(changes: Change[], which: 'before' | 'after') {
    for (const [i, { method, path, body, [which]: target }] of changes.entries()) {
        const security = target.security === undefined ? {} : { [path === bucket ? 'fileSecurity' : 'rowSecurity']: target.security };
        await request(method, path, { body: { ...body, ...security, permissions: target.permissions } });
        process.stdout.write(`\r  ${i + 1} of ${changes.length}`);
    }
    console.log();
}

/** Two people cannot have the same address, nor two profiles the same account. */
async function addUniqueIndexes() {
    const { indexes } = await request<{ indexes: { type: string; attributes?: string[]; columns?: string[] }[] }>('GET', table('users'));
    for (const column of ['user_name', 'user_id']) {
        if (indexes.some((index) => index.type === 'unique' && (index.columns ?? index.attributes ?? []).join() === column)) continue;
        await request('POST', `${table('users')}/indexes`, { body: { key: `unique_${column}`, type: 'unique', columns: [column] } });
        console.log(`  ${column} cannot repeat from now on`);
    }
}

/** Looks from outside, as someone without an account. */
async function check() {
    const everything = await list(`${table('shaders')}/rows`, 'rows');
    const visible = await list(`${table('shaders')}/rows`, 'rows', true);
    const hidden = everything.filter((shader) => shader.public === false);
    const open = async (shaders: Row[]) => {
        const answers = await Promise.all(shaders.map((shader) => request('GET', `${bucket}/files/${text(shader.file_id)}`, { anonymous: true }).then(() => true, () => false)));
        return answers.filter(Boolean).length;
    };
    const [codeOfPublic, codeOfPrivate] = [await open(everything.filter((shader) => shader.public !== false)), await open(hidden)];
    console.log('\nWithout an account:');
    console.log(`  public shaders:  ${visible.filter((shader) => shader.public !== false).length} of ${everything.length - hidden.length} listed, ${codeOfPublic} with their code`);
    console.log(`  private shaders: ${visible.filter((shader) => shader.public === false).length} of ${hidden.length} listed, ${codeOfPrivate} with their code`);
}

/** Asks for something in the terminal. Secrets are not shown while they are written. */
function ask(question: string, secret = false): Promise<string> {
    if (!process.stdin.isTTY) return Promise.resolve('');
    return new Promise((resolve) => {
        const terminal = createInterface({ input: process.stdin, output: process.stdout, terminal: true, historySize: 0 });
        if (secret) {
            process.stdout.write(question);
            Object.assign(terminal, { _writeToOutput: () => {} });
        }
        terminal.question(secret ? '' : question, (answer) => {
            terminal.close();
            if (secret) console.log();
            resolve(answer.trim());
        });
    });
}

async function main() {
    const restoring = process.argv.indexOf('--restore');
    key = await ask('API key (not shown, empty to only look): ', true);

    if (restoring !== -1) {
        const file = process.argv[restoring + 1];
        if (!file || !key) throw new Error('Going back needs the file with the copy, and a key');
        const changes = (JSON.parse(readFileSync(file, 'utf8')) as Change[]).reverse();
        if ((await ask(`Type "restore" to undo ${changes.length} changes: `)) !== 'restore') return console.log('Nothing changed');
        return write(changes, 'before');
    }

    console.log('\nReading what there is');
    const changes = await findChanges();
    if (!changes.length) console.log('  Everything has the right permissions');
    else show(changes);
    if (!key) return console.log('Nothing changed: this was only a look, without the tables and the storage');

    if (changes.length) {
        if ((await ask(`Type "apply" to make these ${changes.length} changes: `)) !== 'apply') return console.log('Nothing changed');
        const copy = `appwrite-permissions-${Date.now()}.json`;
        writeFileSync(copy, JSON.stringify(changes, null, 2));
        console.log(`  The permissions of before are in ${copy}`);
        await write(changes, 'after');
        const left = await findChanges();
        if (left.length) throw new Error(`${left.length} things still have other permissions. Run this again`);
    }
    await addUniqueIndexes();
    await check();
}

main().catch((error: unknown) => {
    console.error(`\n${error instanceof Error ? error.message : String(error)}`);
    process.exitCode = 1;
});
