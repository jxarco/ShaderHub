import { beforeEach, describe, expect, it, vi } from 'vitest';
import { asked, failing, reset, stored, tables, writes } from '../../functions/community/fake-appwrite';
import type { Project } from '@/format/project';
import type { User } from './account';
import { NEW_DETAILS, readTags } from './details';

/** Who is signed in. */
const session = vi.hoisted(() => ({ userId: 'ana', verified: true }));

// The function is the real one, with tables and files of its own
vi.mock('./connection', async () => {
    const { act } = await import('../../functions/community/actions');
    const { Refusal } = await import('../../functions/community/context');
    const functions = {
        createExecution: async ({ body }: { body: string }) => {
            const answer = (responseStatusCode: number, value: object) => ({ responseStatusCode, responseBody: JSON.stringify(value) });
            return act(JSON.parse(body), asked(session.userId, session)).then(
                (value) => answer(200, value),
                (error: unknown) => (error instanceof Refusal ? answer(error.status, { problem: error.message }) : answer(500, {}))
            );
        }
    };
    const readable = ({ $permissions }: { $permissions: string[] }) => $permissions.includes('read("any")') || $permissions.includes(`read("user:${session.userId}")`);
    const rowsOf = {
        listRows: async ({ queries: [[, author]] }: { queries: unknown[][] }) => {
            const rows = [...tables.shaders.values()].filter((row) => row.author_id === author && readable(row));
            return { rows, total: rows.length };
        },
        getRow: async ({ rowId }: { rowId: string }) => {
            const row = tables.shaders.get(rowId);
            if (!row || !readable(row)) throw Object.assign(new Error('Not found'), { code: 404 });
            return row;
        }
    };
    const storage = { listFiles: async ({ queries: [[, names]] }: { queries: [string, string[]][] }) => ({ files: [...stored.values()].filter((file) => names.includes(file.name) && readable(file)) }) };
    const client = { call: async (_: string, url: URL) => stored.get(url.pathname.split('/').at(-2)!)!.file.text() };
    const Query = { equal: (...query: unknown[]) => query, limit: () => [], offset: () => [], orderDesc: () => [] };
    return { getConnection: async () => ({ client, functions, tables: rowsOf, storage, Query }) };
});
vi.mock('./community', async (original) => {
    const listCommunityShaders = Object.assign(async () => [{ id: 'theirs', name: 'Waves', remixable: false, author: { id: 'leo', name: 'Leo' } }], { forget: () => {} });
    return { ...(await original<typeof import('./community')>()), listAssets: async () => [], listCommunityShaders };
});

const { ChangedElsewhere, copyProblem, createShader, deleteShader, describe: describeShader, detailsOf, listOwnShaders, openOwnShader, updateDetails, updateShader } = await import('./own-shaders');

const ANA: User = { id: 'ana', name: 'Ana', email: '', verified: true, needsHandle: false, profile: null };
const LEO: User = { ...ANA, id: 'leo' };
const PROJECT: Project = {
    version: 2,
    id: 'draft',
    name: 'Waves',
    language: 'glsl',
    updatedAt: 1,
    passes: [{ id: 'a', type: 'image', name: 'Image', code: 'void mainImage() {} // ñ', channels: [{ kind: 'texture', asset: 'local:abc', filter: 'linear', wrap: 'clamp' }, null, null, null] }]
};
const PICTURE_BYTES = new Uint8Array(100_000).map((_, i) => [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a][i] ?? i);
const PICTURE = new Blob([PICTURE_BYTES], { type: 'image/png' });
const DETAILS = { ...NEW_DETAILS, name: 'Waves' };

beforeEach(() => {
    const local = new Map<string, string>();
    vi.stubGlobal('localStorage', { getItem: (key: string) => local.get(key) ?? null, setItem: (key: string, value: string) => local.set(key, value), removeItem: (key: string) => local.delete(key) });
    vi.stubGlobal('location', { origin: 'https://example.com' });
    Object.assign(session, { userId: 'ana', verified: true });
    reset();
});

describe('saving a shader', () => {
    it('is private unless its author says otherwise, and opens as it was', async () => {
        const shader = await createShader(ANA, PROJECT, DETAILS, PICTURE);
        expect(shader).toMatchObject({ name: 'Waves', isPublic: false, language: 'glsl', picture: null, author: { id: 'ana' } });
        expect(new Uint8Array(await stored.get(shader.pictureId!)!.file.arrayBuffer())).toEqual(PICTURE_BYTES);
        const opened = await openOwnShader(ANA, shader.id);
        expect(opened!.project).toEqual({ ...PROJECT, id: shader.id, updatedAt: 0, base: shader.fileId });
        expect(await listOwnShaders(ANA)).toEqual([shader]);
        session.userId = 'leo';
        expect(await openOwnShader(LEO, shader.id)).toBeNull();
    });

    it('never uploads an image of the browser, but keeps it there', async () => {
        const { id } = await createShader(ANA, PROJECT, DETAILS, null);
        expect(writes).toEqual(['upload application/json', 'create shaders']);
        expect(localStorage.getItem(`shaderhub:images:${id}`)).toBe('local:abc');
    });

    it('says how big a huge file is, without sending it', async () => {
        const huge = { ...PROJECT, passes: [{ ...PROJECT.passes[0], code: 'x'.repeat(200_000) }] };
        await expect(createShader(ANA, huge, DETAILS, null)).rejects.toThrow(/196 KB/);
        expect(writes).toEqual([]);
    });

    it('tells why it was refused, or that it did not work', async () => {
        session.verified = false;
        await expect(createShader(ANA, PROJECT, { ...DETAILS, isPublic: true }, null)).rejects.toThrow(/Confirm your email/);
        failing.add('create shaders');
        await expect(createShader(ANA, PROJECT, DETAILS, null)).rejects.toMatchObject({ code: 500 });
    });
});

describe('saving it again', () => {
    const edited = async () => {
        const { id, fileId } = await createShader(ANA, PROJECT, DETAILS, PICTURE);
        writes.length = 0;
        return { ...PROJECT, id, base: fileId, name: 'Waves 2' };
    };

    it('gives what is now in the account', async () => {
        const project = await edited();
        const shader = await updateShader(ANA, project, PICTURE);
        expect(shader).toMatchObject({ id: project.id, name: 'Waves 2' });
        expect(shader!.fileId).not.toBe(project.base);
        expect(stored.size).toBe(2);
    });

    it('asks before writing over changes from somewhere else', async () => {
        const project = { ...(await edited()), base: 'older' };
        await expect(updateShader(ANA, project, null)).rejects.toBeInstanceOf(ChangedElsewhere);
        expect(writes).toEqual([]);
        expect(await updateShader(ANA, project, null, true)).not.toBeNull();
    });

    it('says when it is not in this account', async () => {
        expect(await updateShader(ANA, { ...PROJECT, id: 'deleted', base: 'x' }, null)).toBeNull();
        const project = await edited();
        session.userId = 'leo';
        expect(await updateShader(LEO, project, null)).toBeNull();
    });
});

it('shows a picture to everyone only while the shader is public', async () => {
    const shader = await createShader(ANA, PROJECT, DETAILS, PICTURE);
    const open = await updateDetails(ANA, shader, { ...detailsOf(shader), isPublic: true, tags: ['sea'] });
    expect(open).toMatchObject({ isPublic: true, tags: ['sea'], pictureId: shader.pictureId });
    expect(open.picture).toContain(shader.pictureId);
    expect(await updateDetails(ANA, open, { ...detailsOf(open), isPublic: false })).toMatchObject({ isPublic: false, picture: null });
});

it('deletes everything of a shader', async () => {
    const shader = await createShader(ANA, PROJECT, DETAILS, PICTURE);
    await deleteShader(shader);
    expect([tables.shaders.size, stored.size, localStorage.getItem(`shaderhub:images:${shader.id}`)]).toEqual([0, 0, null]);
});

it('respects who does not want copies', async () => {
    const copy = { ...PROJECT, origin: { id: 'theirs', name: 'Waves', author: 'Leo' } };
    expect(await copyProblem(ANA, copy)).toMatch(/Leo does not let/);
    expect(await copyProblem(LEO, copy)).toBeNull();
    expect(await copyProblem(ANA, PROJECT)).toBeNull();
});

it('reads tags, and keeps a description that did not change', () => {
    expect(readTags(' #sea, noise,,sea , a b,1,2,3')).toEqual(['sea', 'noise', 'a b', '1', '2']);
    const before = { source: '<u>old</u>', editable: 'old' };
    expect(describeShader('old ', before)).toBe('<u>old</u>');
    expect(describeShader('**new**', before)).toBe('<b>new</b>');
});
