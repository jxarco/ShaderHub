import { beforeEach, describe, expect, it, vi } from 'vitest';
import type { Project } from '@/format/project';

const PROJECT: Project = { version: 2, id: 'draft', name: 'Old name', language: 'glsl', updatedAt: 1, passes: [{ id: 'a', type: 'image', name: 'Image', code: 'void mainImage() {}', channels: [null, null, null, null] }] };
const SHADERS = [
    { $id: 'waves', name: 'Waves', author_id: 'ana', backend: 'webgl', public: true, file_id: 'code' },
    { $id: 'secret', name: 'Secret', author_id: 'ana', backend: 'webgl', public: false, file_id: 'code' }
];

/** What was asked for: the path, and the values of its filters. */
let asked: string[] = [];
let picturesFail = false;

function answer(url: URL): unknown {
    const queries = [...url.searchParams].filter(([name]) => name.startsWith('queries')).map(([, query]) => JSON.parse(query) as { method: string; attribute?: string; values: unknown[] });
    const value = (attribute: string) => queries.find((query) => query.attribute === attribute)?.values[0];
    const place = url.pathname.split('/').at(-1) === 'documents' ? url.pathname.split('/').at(-2)! : url.pathname.split('/').at(-1)!;
    asked.push(place);
    // Only the ones that pass every filter, as Appwrite does
    const found = SHADERS.filter(({ $id, public: isPublic }) => (value('$id') ?? $id) === $id && (isPublic || !queries.some(({ method }) => method === 'or')));
    if (place === 'shaders') return { documents: found, total: found.length };
    if (place === 'users') return { documents: [{ user_id: 'ana', user_name: 'ana', display_name: 'Ana', public: true }], total: 1 };
    if (place === 'files') return picturesFail ? null : { files: [{ $id: 'picture', name: '_preview_waves.png' }], total: 1 };
    if (place === 'view') return PROJECT;
    return { documents: [], total: 0 };
}

let community: typeof import('./community');
beforeEach(async () => {
    asked = [];
    picturesFail = false;
    vi.stubGlobal('location', { origin: 'https://shaderhub.dev' });
    vi.stubGlobal('fetch', async (url: string) => {
        const value = answer(new URL(url));
        return value ? Response.json(value) : new Response(null, { status: 500 });
    });
    vi.resetModules();
    community = await import('./community');
});

describe('opening one shader', () => {
    it('does not ask for the others', async () => {
        const opened = await community.openCommunityShader('waves');
        expect(opened!.project).toMatchObject({ id: 'waves', name: 'Waves' });
        expect(opened!.shader).toMatchObject({ author: { id: 'ana', name: 'Ana', handle: 'ana' }, picture: expect.stringContaining('/files/picture/') });
        expect(asked.toSorted()).toEqual(['assets', 'files', 'shaders', 'users', 'view']);
    });

    it('uses the list when it is already here', async () => {
        await community.listCommunityShaders();
        asked = [];
        expect((await community.openCommunityShader('waves'))!.shader.author.name).toBe('Ana');
        expect(asked.toSorted()).toEqual(['assets', 'view']);
    });

    it('works without its picture', async () => {
        picturesFail = true;
        expect((await community.openCommunityShader('waves'))!.shader.picture).toBeNull();
    });

    it('finds nothing when it is private, or is not there', async () => {
        expect(await community.openCommunityShader('secret')).toBeNull();
        expect(await community.openCommunityShader('other')).toBeNull();
    });
});
