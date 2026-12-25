import { beforeEach, describe, expect, it } from 'vitest';
import { COLLECTION_LIMITS } from '../../src/data/collection-limits';
import { act } from './actions';
import type { SavedCollection } from './collections';
import { add, asked, refused, reset, tables, writes } from './fake-appwrite';

const as = (userId: string, action: object, options = {}) => act(action, asked(userId, options)) as Promise<SavedCollection>;
const create = (userId: string, changes = {}, options = {}) => as(userId, { action: 'create-collection', name: 'Noise', isPublic: false, ...changes }, options);
const collect = (userId: string, { row }: SavedCollection, shaderId: string, inside = true) => as(userId, { action: 'collect', collectionId: row.$id, shaderId, inside });

beforeEach(() => {
    reset();
    add('shaders', 'mine', { author_id: 'ana', public: false });
    add('shaders', 'open', { author_id: 'leo', public: true });
    add('shaders', 'secret', { author_id: 'leo', public: false });
});

describe('a collection', () => {
    it('is private or public, and can start with a shader', async () => {
        expect((await create('ana', { name: ' Noise ' })).row).toMatchObject({ name: 'Noise', author_id: 'ana', shaders: [], $permissions: ['read("user:ana")'] });
        expect((await create('ana', { isPublic: true, shaderId: 'open' })).row).toMatchObject({ shaders: ['open'], $permissions: ['read("any")'] });
        await expect(create('ana', { shaderId: 'secret' })).rejects.toMatchObject(refused(404));
    });

    it('needs an account, a name, and a confirmed email to be public', async () => {
        await expect(create('')).rejects.toMatchObject(refused(401));
        await expect(create('ana', { name: ' ' })).rejects.toMatchObject(refused(400));
        await expect(create('ana', { isPublic: true }, { verified: false })).rejects.toMatchObject(refused(403, /email/));
        expect(writes).toEqual([]);
        const saved = await create('ana', {}, { verified: false });
        await expect(as('ana', { action: 'change-collection', collectionId: saved.row.$id, name: 'x', isPublic: true }, { verified: false })).rejects.toMatchObject(refused(403));
    });

    it('has shaders that its owner can see, once each and in order', async () => {
        const saved = await create('ana');
        for (const id of ['open', 'mine', 'open']) await collect('ana', saved, id);
        expect(tables.collections.get(saved.row.$id)!.shaders).toEqual(['open', 'mine']);
        await expect(collect('ana', saved, 'secret')).rejects.toMatchObject(refused(404));
        // Also one that is not there any more
        tables.shaders.delete('open');
        expect((await collect('ana', saved, 'open', false)).row.shaders).toEqual(['mine']);
    });

    it('has limits', async () => {
        const saved = await create('ana');
        tables.collections.get(saved.row.$id)!.shaders = Array.from({ length: COLLECTION_LIMITS.shaders }, (_, i) => `${i}`);
        await expect(collect('ana', saved, 'open')).rejects.toMatchObject(refused(403, /100/));
        for (let i = 1; i < COLLECTION_LIMITS.collections; i++) await create('ana');
        await expect(create('ana')).rejects.toMatchObject(refused(403, /30/));
        await create('leo');
    });

    it('is only changed by its owner', async () => {
        const saved = await create('ana', { isPublic: true });
        writes.length = 0;
        const collectionId = saved.row.$id;
        for (const action of [{ action: 'change-collection', collectionId, name: 'x', isPublic: false }, { action: 'collect', collectionId, shaderId: 'open', inside: true }, { action: 'delete-collection', collectionId }]) await expect(as('leo', action)).rejects.toMatchObject(refused(404));
        expect(writes).toEqual([]);
        expect((await as('ana', { action: 'change-collection', collectionId, name: 'Waves', isPublic: false })).row).toMatchObject({ name: 'Waves', $permissions: ['read("user:ana")'] });
        await as('ana', { action: 'delete-collection', collectionId });
        expect(tables.collections.size).toBe(0);
    });
});
