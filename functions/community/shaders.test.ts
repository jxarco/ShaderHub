import { beforeEach, describe, expect, it } from 'vitest';
import { MAX_PICTURE } from '../../src/data/details';
import type { Project } from '../../src/format/project';
import { act, type Action } from './actions';
import { add, asked, at, failing, NOW, refused, reset, stored, tables, writes } from './fake-appwrite';
import { SHADER_LIMITS, type Saved } from './shaders';

const PROJECT: Project = { version: 2, id: 'draft', name: 'Waves', language: 'glsl', updatedAt: 1, passes: [{ id: 'a', type: 'image', name: 'Image', code: 'vec4 mainImage() {}', channels: [null, null, null, null] }] };
const png = (size = 100) => Buffer.concat([Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]), Buffer.alloc(size)]).toString('base64');
const DETAILS = { name: 'Waves', description: 'The <b>sea</b>', tags: ['sea'], isPublic: false, remixable: true };

const as = (userId: string, action: Action | object, options = {}) => act(action, asked(userId, options)) as Promise<Saved>;
const create = (userId: string, changes: { project?: object; details?: object; picture?: string | null } = {}, options = {}) =>
    as(userId, { action: 'create-shader', code: JSON.stringify({ ...PROJECT, ...changes.project }), picture: changes.picture === undefined ? png() : changes.picture, details: { ...DETAILS, ...changes.details } }, options);
const update = (userId: string, { row }: Saved, changes = {}) => as(userId, { action: 'update-shader', shaderId: row.$id, base: row.file_id, overwrite: false, code: JSON.stringify({ ...PROJECT, name: 'Waves 2' }), picture: null, ...changes });
const change = (userId: string, { row }: Saved, details = {}, options = {}) => as(userId, { action: 'change-details', shaderId: row.$id, details: { ...DETAILS, ...details } }, options);
const everyone = () => [...tables.shaders.values(), ...tables.interactions.values(), ...stored.values()].map(({ $permissions }) => $permissions.join());
const readCode = async ({ row }: Saved) => JSON.parse(await stored.get(row.file_id as string)!.file.text());

beforeEach(() => {
    reset();
    add('users', 'ana', { user_id: 'ana', user_name: 'ana', display_name: 'Ana' });
});

describe('a new shader', () => {
    it('is only for its author, who cannot change it directly either', async () => {
        const saved = await create('ana');
        expect(everyone()).toEqual(Array(3).fill('read("user:ana")'));
        expect(saved.row).toMatchObject({ name: 'Waves', description: 'The <b>sea</b>', tags: ['sea'], author_id: 'ana', author_name: 'Ana', backend: 'webgl', public: false, like_count: 0 });
        expect(saved.picture!.name).toBe(`_preview_${saved.row.$id}.png`);
        expect(await readCode(saved)).toEqual({ ...PROJECT, id: saved.row.$id, updatedAt: undefined });
        expect((await create('leo')).row.author_name).toBe('leo account');
    });

    it('needs an account, and a confirmed email to be public', async () => {
        await expect(create('')).rejects.toMatchObject(refused(401));
        await expect(create('ana', { details: { isPublic: true } }, { verified: false })).rejects.toMatchObject(refused(403, /email/));
        expect(writes).toEqual([]);
        await create('ana', {}, { verified: false });
        await create('ana', { details: { isPublic: true } });
        expect([...tables.shaders.values()].map((row) => row.public)).toEqual([false, true]);
    });

    it('has limits, in an hour and in total', async () => {
        for (let i = 0; i < SHADER_LIMITS.recent.most; i++) await create('ana', { picture: null });
        await expect(create('ana')).rejects.toMatchObject(refused(429));
        await create('leo');
        await create('ana', {}, { now: NOW + 61 * 60_000 });
        for (let i = 0; i < SHADER_LIMITS.total; i++) add('shaders', `${i}`, { author_id: 'ana' });
        await expect(create('ana', {}, { now: NOW + 61 * 60_000 })).rejects.toMatchObject(refused(403, /200/));
    });

    it('can only be a shader', async () => {
        for (const code of ['', 'hello', '{}', '{"version":2}', null, 5]) await expect(as('ana', { action: 'create-shader', code, picture: null, details: DETAILS })).rejects.toMatchObject(refused(400));
        for (const character of ['x', 'é']) await expect(create('ana', { project: { passes: [{ ...PROJECT.passes[0], code: character.repeat(127 * 1024) }], ...(character === 'x' && { name: 'x'.repeat(2000) }) } })).rejects.toMatchObject(refused(400, /128 KB/));
        expect(stored.size).toBe(0);
        const { row } = await create('ana', { project: { extra: 'x'.repeat(1000) } });
        expect(await stored.get(row.file_id as string)!.file.text()).not.toContain('extra');
    });

    it('goes without its picture when that is not a small PNG', async () => {
        for (const picture of [null, 'hello', Buffer.from('<svg onload="x()"/>').toString('base64'), png(MAX_PICTURE)]) expect((await create('ana', { picture })).picture).toBeNull();
    });

    it('does not trust what it is told', async () => {
        const { row } = await create('ana', { details: { name: ' ', description: '<img src=x onerror=x> <a href="javascript:x">y</a>', tags: ['#a', 'a', 5, 'b', 'c', 'd', 'e', 'f'], like_count: 99, author_id: 'leo' } });
        expect(row).toMatchObject({ name: 'Untitled shader', tags: ['a', 'b', 'c', 'd', 'e'], like_count: 0, author_id: 'ana' });
        expect(row.description).not.toMatch(/<(img|a)/);
    });

    it('respects who does not want copies', async () => {
        add('shaders', 'closed', { author_id: 'leo', remixable: false });
        add('shaders', 'open', { author_id: 'leo', remixable: null });
        const from = (id: string) => ({ project: { origin: { id, name: 'x', author: 'Leo' } } });
        await expect(create('ana', from('closed'))).rejects.toMatchObject(refused(403, /copies/));
        expect((await create('leo', from('closed'))).row.original_id).toBe('closed');
        expect((await create('ana', from('open'))).row.original_id).toBe('open');
        expect((await create('ana', from('deleted'))).row.original_id).toBeUndefined();
    });

    it('leaves nothing behind when it fails', async () => {
        failing.add('create shaders');
        await expect(create('ana')).rejects.toMatchObject({ status: 500 });
        failing.clear();
        await expect(create('ana', { details: { description: 'x'.repeat(6000) } })).rejects.toMatchObject(refused(400, /too long/));
        expect([stored.size, tables.shaders.size]).toEqual([0, 0]);
    });
});

describe('saving it again', () => {
    it('deletes the old code when the new one is in its place, and keeps the picture until there is another', async () => {
        const first = await create('ana');
        const oldFile = first.row.file_id;
        writes.length = 0;
        const second = await update('ana', { ...first, row: { ...first.row } });
        expect(writes).toEqual(['upload application/json', 'update shaders', 'remove file']);
        expect(second.row).toMatchObject({ $id: first.row.$id, name: 'Waves 2' });
        expect(stored.has(oldFile as string)).toBe(false);
        expect(second.picture!.$id).toBe(first.picture!.$id);
        const third = await update('ana', second, { picture: png() });
        expect(third.picture!.$id).not.toBe(first.picture!.$id);
        expect(stored.size).toBe(2);
    });

    it('does not write over something newer unless it is told to', async () => {
        const saved = await create('ana');
        await expect(update('ana', saved, { base: 'older' })).rejects.toMatchObject(refused(409));
        await expect(update('ana', saved, { base: 'older', overwrite: 'yes' })).rejects.toMatchObject(refused(409));
        await update('ana', saved, { base: 'older', overwrite: true });
    });

    it('is only for its author', async () => {
        const [secret, open] = [await create('ana'), await create('ana', { details: { isPublic: true } })];
        writes.length = 0;
        for (const [saved, status] of [[secret, 404], [open, 403]] as const) {
            await expect(update('leo', saved)).rejects.toMatchObject(refused(status));
            await expect(change('leo', saved)).rejects.toMatchObject(refused(status));
            await expect(as('leo', { action: 'delete-shader', shaderId: saved.row.$id })).rejects.toMatchObject(refused(status));
        }
        expect(writes).toEqual([]);
    });

    it('keeps the old code when it fails', async () => {
        const saved = await create('ana');
        failing.add('update shaders');
        await expect(update('ana', saved)).rejects.toMatchObject({ status: 500 });
        expect([...stored.keys()]).toEqual([saved.row.file_id, saved.picture!.$id]);
    });
});

describe('with what others said about it', () => {
    const popular = async () => {
        const saved = await create('ana', { details: { isPublic: true } });
        for (let i = 0; i < 130; i++) add('interactions', `like ${i}`, { type: 'like', shader_id: saved.row.$id, author_id: `fan${i}`, $permissions: ['read("any")', `update("user:fan${i}")`] });
        add('interactions', 'other', { type: 'comment', shader_id: 'other', author_id: 'leo', $permissions: ['read("any")'] });
        return saved;
    };

    it('becomes private, and public again', async () => {
        const saved = await popular();
        await change('ana', saved);
        expect(everyone().filter((permissions) => permissions.includes('any'))).toHaveLength(1);
        expect(tables.interactions.get('like 129')!.$permissions).toEqual(['read("user:fan129")', 'read("user:ana")']);
        await expect(change('ana', saved, { isPublic: true }, { verified: false })).rejects.toMatchObject(refused(403));
        await change('ana', saved, { isPublic: true });
        expect(new Set(everyone())).toEqual(new Set(['read("any")']));
    });

    it('finishes hiding everything when it stopped halfway', async () => {
        const saved = await popular();
        failing.add('update interactions');
        await expect(change('ana', saved)).rejects.toMatchObject({ status: 500 });
        // Nobody finds it any more, even now
        expect(tables.shaders.get(saved.row.$id)).toMatchObject({ public: false, $permissions: ['read("user:ana")'] });
        failing.clear();
        await change('ana', saved);
        expect(everyone().filter((permissions) => permissions.includes('any'))).toHaveLength(1);
    });

    it('goes away for good', async () => {
        const saved = await popular();
        await as('ana', { action: 'delete-shader', shaderId: saved.row.$id });
        expect([[...tables.interactions.keys()], stored.size, tables.shaders.size]).toEqual([['other'], 0, 0]);
    });
});

it('leaves an old description and its tags as they were when they do not change', async () => {
    const [description, tags] = ['<span>old</span>', ['1', '2', '3', '4', '5', '6']];
    add('shaders', 'old', { author_id: 'ana', public: true, description, tags, $createdAt: at(-9999) });
    const { row } = await as('ana', { action: 'change-details', shaderId: 'old', details: { ...DETAILS, name: 'New', description, tags, isPublic: true } });
    expect(row).toMatchObject({ name: 'New', description, tags });
});
