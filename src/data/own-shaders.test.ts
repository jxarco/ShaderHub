import { beforeEach, describe, expect, it, vi } from 'vitest';
import type { Project } from '@/format/project';
import type { User } from './account';

type Item = Record<string, unknown> & { $id: string; $permissions: string[] };

/** What Appwrite has. A step whose name is in `fail` does not work. */
const server = vi.hoisted(() => ({ rows: new Map<string, Item>(), files: new Map<string, Item>(), code: new Map<string, string>(), steps: [] as string[], fail: '', next: 0 }));

vi.mock('./connection', () => {
    const step = (name: string) => {
        server.steps.push(name);
        if (server.fail === name) throw Object.assign(new Error(name), { code: 500 });
    };
    const found = (item: Item | undefined) => {
        if (!item) throw Object.assign(new Error('Not found'), { code: 404 });
        return item;
    };
    const tables = {
        listRows: async ({ queries: [[, author]] }: { queries: unknown[][] }) => {
            const rows = [...server.rows.values()].filter((row) => row.author_id === author);
            return { rows, total: rows.length };
        },
        getRow: async ({ rowId }: { rowId: string }) => ({ ...found(server.rows.get(rowId)) }),
        createRow: async ({ rowId, data, permissions }: { rowId: string; data: object; permissions: string[] }) => {
            step('create row');
            server.rows.set(rowId, { $id: rowId, $permissions: permissions, $createdAt: '2026-12-25', ...data });
            return server.rows.get(rowId);
        },
        updateRow: async ({ rowId, data, permissions }: { rowId: string; data: object; permissions?: string[] }) => {
            step('update row');
            return Object.assign(found(server.rows.get(rowId)), data, permissions && { $permissions: permissions });
        },
        deleteRow: async ({ rowId }: { rowId: string }) => {
            step('delete row');
            server.rows.delete(rowId);
        }
    };
    const storage = {
        listFiles: async ({ queries: [[, names]] }: { queries: [string, string[]][] }) => ({ files: [...server.files.values()].filter(({ name }) => names.includes(name as string)) }),
        createFile: async ({ fileId, file, permissions }: { fileId: string; file: File; permissions: string[] }) => {
            step(file.type === 'image/png' ? 'upload picture' : 'upload code');
            server.files.set(fileId, { $id: fileId, name: file.name, $permissions: permissions });
            server.code.set(fileId, await file.text());
            return { $id: fileId };
        },
        updateFile: async ({ fileId, permissions }: { fileId: string; permissions: string[] }) => {
            step('update file');
            found(server.files.get(fileId)).$permissions = permissions;
        },
        deleteFile: async ({ fileId }: { fileId: string }) => {
            step('delete file');
            server.files.delete(fileId);
        }
    };
    const client = { call: async (_: string, url: URL) => server.code.get(url.pathname.split('/').at(-2)!) };
    const Query = { equal: (...query: unknown[]) => query, limit: () => [], offset: () => [], orderDesc: () => [] };
    return { getConnection: async () => ({ client, tables, storage, Query, ID: { unique: () => `new${server.next++}` } }) };
});
vi.mock('./community', async (original) => {
    const listCommunityShaders = Object.assign(async () => [{ id: 'theirs', name: 'Waves', remixable: false, author: { id: 'leo', name: 'Leo' } }], { forget: () => {} });
    return { ...(await original<typeof import('./community')>()), listAssets: async () => [], listCommunityShaders };
});

const { ChangedElsewhere, copyProblem, createShader, deleteShader, describe: describeShader, detailsOf, listOwnShaders, NEW_DETAILS, openOwnShader, readTags, updateDetails, updateShader } = await import('./own-shaders');

const ANA: User = { id: 'ana', name: 'Ana', email: '', verified: true, needsHandle: false, profile: null };
const LEO: User = { ...ANA, id: 'leo' };
const PROJECT: Project = {
    version: 2,
    id: 'draft',
    name: 'Waves',
    language: 'glsl',
    updatedAt: 1,
    passes: [{ id: 'a', type: 'image', name: 'Image', code: 'void mainImage() {}', channels: [{ kind: 'texture', asset: 'local:abc', filter: 'linear', wrap: 'clamp' }, null, null, null] }]
};
const PICTURE = new Blob(['picture'], { type: 'image/png' });
const DETAILS = { ...NEW_DETAILS, name: 'Waves' };
const readers = () => [...server.rows.values(), ...server.files.values()].map(({ $permissions }) => $permissions[0]);

beforeEach(() => {
    const stored = new Map<string, string>();
    vi.stubGlobal('localStorage', { getItem: (key: string) => stored.get(key) ?? null, setItem: (key: string, value: string) => stored.set(key, value), removeItem: (key: string) => stored.delete(key) });
    vi.stubGlobal('location', { origin: 'https://example.com' });
    server.rows.clear();
    server.files.clear();
    Object.assign(server, { steps: [], fail: '' });
});

describe('saving a shader', () => {
    it('is private unless its author says otherwise, and opens as it was', async () => {
        const shader = await createShader(ANA, PROJECT, DETAILS, PICTURE);
        expect(readers()).toEqual(Array(3).fill('read("user:ana")'));
        expect(shader).toMatchObject({ name: 'Waves', isPublic: false, language: 'glsl', picture: null, author: { id: 'ana' } });
        const opened = await openOwnShader(ANA, shader.id);
        expect(opened!.project).toEqual({ ...PROJECT, id: shader.id, updatedAt: 0, base: shader.fileId });
        expect(await openOwnShader(LEO, shader.id)).toBeNull();
        expect(await listOwnShaders(ANA)).toHaveLength(1);
    });

    it('never uploads an image of the browser, but keeps it there', async () => {
        const { id } = await createShader(ANA, PROJECT, DETAILS, null);
        expect(server.steps).toEqual(['upload code', 'create row']);
        expect(localStorage.getItem(`shaderhub:images:${id}`)).toBe('local:abc');
    });

    it('does not take huge files', async () => {
        const huge = { ...PROJECT, passes: [{ ...PROJECT.passes[0], code: 'x'.repeat(200_000) }] };
        await expect(createShader(ANA, huge, DETAILS, null)).rejects.toThrow(/128 KB/);
        expect(server.files.size).toBe(0);
    });

    it('leaves nothing behind when it fails', async () => {
        server.fail = 'create row';
        await expect(createShader(ANA, PROJECT, DETAILS, PICTURE)).rejects.toMatchObject({ code: 500 });
        expect(server.files.size).toBe(0);
    });
});

describe('saving it again', () => {
    const edited = async () => {
        const { id, fileId } = await createShader(ANA, PROJECT, DETAILS, PICTURE);
        server.steps = [];
        return { ...PROJECT, id, base: fileId, name: 'Waves 2' };
    };

    it('deletes the old code only when the new one is in its place', async () => {
        const project = await edited();
        const shader = await updateShader(ANA, project, PICTURE);
        expect(server.steps.slice(0, 3)).toEqual(['upload code', 'update row', 'delete file']);
        expect(shader).toMatchObject({ id: project.id, name: 'Waves 2' });
        expect(shader!.fileId).not.toBe(project.base);
        expect(server.files.size).toBe(2);
    });

    it('keeps the old one when it fails', async () => {
        const project = await edited();
        server.fail = 'update row';
        await expect(updateShader(ANA, project, null)).rejects.toMatchObject({ code: 500 });
        expect(server.files.has(project.base)).toBe(true);
        expect(server.files.size).toBe(2);
    });

    it('asks before writing over changes from somewhere else', async () => {
        const project = { ...(await edited()), base: 'older' };
        await expect(updateShader(ANA, project, null)).rejects.toBeInstanceOf(ChangedElsewhere);
        expect(server.steps).toEqual([]);
        expect(await updateShader(ANA, project, null, true)).not.toBeNull();
    });

    it('says when it is not there any more', async () => {
        expect(await updateShader(ANA, { ...PROJECT, id: 'deleted', base: 'x' }, null)).toBeNull();
    });
});

it('moves the code and the picture with the shader when it becomes public or private', async () => {
    const shader = await createShader(ANA, PROJECT, DETAILS, PICTURE);
    const open = await updateDetails(ANA, shader, { ...detailsOf(shader), isPublic: true, tags: ['sea'] });
    expect(readers()).toEqual(Array(3).fill('read("any")'));
    expect(open).toMatchObject({ isPublic: true, tags: ['sea'] });
    expect(open.picture).toContain(open.pictureId);
    server.steps = [];
    await updateDetails(ANA, open, { ...detailsOf(open), isPublic: false });
    expect(readers()).toEqual(Array(3).fill('read("user:ana")'));
    expect(server.steps).toEqual(['update row', 'update file', 'update file']);
});

it('deletes everything of a shader', async () => {
    await deleteShader(await createShader(ANA, PROJECT, DETAILS, PICTURE));
    expect([server.rows.size, server.files.size]).toEqual([0, 0]);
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
