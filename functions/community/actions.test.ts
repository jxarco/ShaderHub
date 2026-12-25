import { beforeEach, describe, expect, it } from 'vitest';
import { act, LIMITS, type Action } from './actions';
import { Failure, type Condition, type Database, type Row, type Table } from './database';

const NOW = Date.parse('2026-12-25T12:00:00Z');
const at = (minutes: number) => new Date(NOW + minutes * 60_000).toISOString();

let tables: Record<Table, Map<string, Row & { $permissions?: string[] }>>;
let writes: string[];

const matches = (row: Row, { method, attribute = '', values }: Condition) => (method === 'equal' ? values.includes(row[attribute]) : method === 'greaterThan' ? String(row[attribute]) > String(values[0]) : true);

const db: Database = {
    list: async (table, conditions) => {
        const rows = [...tables[table].values()].filter((row) => conditions.every((condition) => matches(row, condition)));
        return { rows: rows.slice(0, Number(conditions.find(({ method }) => method === 'limit')?.values[0] ?? 25)), total: rows.length };
    },
    get: async (table, id) => tables[table].get(id) ?? null,
    create: async (table, id, data, permissions) => {
        if (tables[table].has(id)) return false;
        if (String(data.text ?? '').length > 5000) throw new Failure(400, 'Too long');
        tables[table].set(id, { $id: id, $createdAt: at(0), $permissions: permissions, ...data });
        writes.push(`create ${table}`);
        return true;
    },
    update: async (table, id, data) => {
        Object.assign(tables[table].get(id)!, data);
        writes.push(`update ${table}`);
    },
    remove: async (table, id) => {
        tables[table].delete(id);
        writes.push(`remove ${table}`);
    },
    increment: async (table, id, column) => {
        const row = tables[table].get(id)!;
        row[column] = Number(row[column] ?? 0) + 1;
    }
};

const verified = new Set(['ana', 'leo']);
const as = (userId: string, action: Action | object | null, now = NOW) => act(action, { db, userId, isVerified: async () => verified.has(userId), now });
const add = (table: Table, id: string, data: object) => void tables[table].set(id, { $id: id, $createdAt: at(-600), ...data });
const interactions = (type: string) => [...tables.interactions.values()].filter((row) => row.type === type);
const refused = (status: number, problem: RegExp | string = '') => ({ status, message: expect.stringMatching(problem) });

beforeEach(() => {
    tables = { shaders: new Map(), users: new Map(), interactions: new Map() };
    writes = [];
    add('shaders', 'waves', { author_id: 'ana', public: true, like_count: 0, view_count: 7 });
    add('shaders', 'old', { author_id: 'ana', public: null });
    add('shaders', 'secret', { author_id: 'ana', public: false, view_count: 0 });
    for (const id of ['ana', 'leo', 'new']) add('users', id, { user_id: id, user_name: id });
});

describe('likes', () => {
    it('likes once however many times it is asked, and counts it', async () => {
        const both = await Promise.all([as('leo', { action: 'like', shaderId: 'waves', liked: true }), as('leo', { action: 'like', shaderId: 'waves', liked: true })]);
        expect(both.at(-1)).toEqual({ likes: 1 });
        await as('leo', { action: 'like', shaderId: 'waves', liked: true });
        expect(interactions('like')).toMatchObject([{ author_id: 'leo', shader_id: 'waves', $permissions: ['read("any")'] }]);
        expect(tables.shaders.get('waves')!.like_count).toBe(1);
    });

    it('takes back a like from the first version, and leaves the ones of others', async () => {
        add('interactions', 'from v1', { type: 'like', shader_id: 'waves', author_id: 'leo' });
        add('interactions', 'other', { type: 'like', shader_id: 'waves', author_id: 'new' });
        expect(await as('leo', { action: 'like', shaderId: 'waves', liked: false })).toEqual({ likes: 1 });
        expect(interactions('like').map(({ $id }) => $id)).toEqual(['other']);
    });

    it('stops whoever likes too much', async () => {
        for (let i = 0; i < LIMITS.likes.most; i++) add('interactions', `${i}`, { type: 'like', shader_id: `${i}`, author_id: 'leo', $createdAt: at(-5) });
        await expect(as('leo', { action: 'like', shaderId: 'waves', liked: true })).rejects.toMatchObject(refused(429));
        expect(writes).toEqual([]);
        // An hour later
        await as('leo', { action: 'like', shaderId: 'waves', liked: true }, NOW + 3_600_000);
        expect(tables.shaders.get('waves')!.like_count).toBe(1);
    });
});

describe('comments', () => {
    it('saves what was written as rich text that cannot run', async () => {
        await as('leo', { action: 'comment', shaderId: 'old', text: ' **Nice** <img onerror=x> ' });
        expect(interactions('comment')).toMatchObject([{ author_id: 'leo', shader_id: 'old', text: '<b>Nice</b> &lt;img onerror=x&gt;', $permissions: ['read("any")'] }]);
    });

    it('answers in a thread of the same shader', async () => {
        const { id } = (await as('leo', { action: 'comment', shaderId: 'waves', text: 'Hi' })) as { id: string };
        await as('ana', { action: 'comment', shaderId: 'waves', text: 'Hello', threadId: id });
        const [reply] = interactions('comment-reply');
        expect(reply).toMatchObject({ comment_id: id, author_id: 'ana' });
        await expect(as('leo', { action: 'comment', shaderId: 'old', text: 'Hi', threadId: id })).rejects.toMatchObject(refused(404));
        await expect(as('leo', { action: 'comment', shaderId: 'waves', text: 'Hi', threadId: reply.$id })).rejects.toMatchObject(refused(404));
    });

    it('needs an account with its email confirmed and a username', async () => {
        const action = { action: 'comment', shaderId: 'waves', text: 'Hi' };
        await expect(as('', action)).rejects.toMatchObject(refused(401));
        await expect(as('new', action)).rejects.toMatchObject(refused(403, /email/));
        tables.users.delete('leo');
        await expect(as('leo', action)).rejects.toMatchObject(refused(403, /username/));
        expect(writes).toEqual([]);
    });

    it('refuses what is empty, too long, or too much', async () => {
        const say = (text: string) => as('leo', { action: 'comment', shaderId: 'waves', text });
        await expect(say('  ')).rejects.toMatchObject(refused(400));
        await expect(say('a'.repeat(1001))).rejects.toMatchObject(refused(400, /1000/));
        await expect(say('"'.repeat(1000))).rejects.toMatchObject(refused(400, /shorter/));
        for (let i = 0; i < LIMITS.comments.most; i++) await say(`${i}`);
        await expect(say('one more')).rejects.toMatchObject(refused(429));
    });

    it('deletes a comment with its answers, and only for its author', async () => {
        add('interactions', 'hi', { type: 'comment', shader_id: 'waves', author_id: 'leo' });
        add('interactions', 'other', { type: 'comment', shader_id: 'waves', author_id: 'leo' });
        for (let i = 0; i < 130; i++) add('interactions', `answer ${i}`, { type: 'comment-reply', shader_id: 'waves', author_id: 'ana', comment_id: 'hi' });
        await expect(as('ana', { action: 'delete-comment', commentId: 'hi' })).rejects.toMatchObject(refused(403));
        expect(writes).toEqual([]);
        await as('leo', { action: 'delete-comment', commentId: 'hi' });
        expect([...tables.interactions.keys()]).toEqual(['other']);
        // Again, from another tab
        await as('leo', { action: 'delete-comment', commentId: 'hi' });
    });

    it('does not delete likes as if they were comments', async () => {
        add('interactions', 'mine', { type: 'like', shader_id: 'waves', author_id: 'leo' });
        await expect(as('leo', { action: 'delete-comment', commentId: 'mine' })).rejects.toMatchObject(refused(400));
    });
});

describe('private shaders', () => {
    it('do not exist for others', async () => {
        for (const userId of ['', 'leo']) await expect(as(userId, { action: 'view', shaderId: 'secret' })).rejects.toMatchObject(refused(404));
        await expect(as('leo', { action: 'like', shaderId: 'secret', liked: true })).rejects.toMatchObject(refused(404));
        await expect(as('leo', { action: 'comment', shaderId: 'secret', text: 'Hi' })).rejects.toMatchObject(refused(404));
    });

    it('keep what their author says as private as they are', async () => {
        await as('ana', { action: 'comment', shaderId: 'secret', text: 'Fix the noise' });
        expect(interactions('comment')[0].$permissions).not.toContain('read("any")');
        await as('ana', { action: 'view', shaderId: 'secret' });
        expect(tables.shaders.get('secret')!.view_count).toBe(0);
    });
});

it('counts the views of anyone', async () => {
    await as('', { action: 'view', shaderId: 'waves' });
    expect(tables.shaders.get('waves')!.view_count).toBe(8);
});

it('refuses anything else', async () => {
    for (const asked of [null, 'like', [], { action: 'delete' }, { action: 'constructor' }]) await expect(act(asked, { db, userId: 'leo', isVerified: async () => true, now: NOW })).rejects.toMatchObject(refused(400));
    await expect(as('leo', { action: 'like', shaderId: { $id: 'waves' }, liked: true })).rejects.toMatchObject(refused(404));
});
