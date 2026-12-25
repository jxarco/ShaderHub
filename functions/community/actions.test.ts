import { beforeEach, describe, expect, it } from 'vitest';
import { act, LIMITS } from './actions';
import { add, asked, at, NOW, refused, reset, tables, writes } from './fake-appwrite';

const verified = new Set(['ana', 'leo']);
const as = (userId: string, action: unknown, now = NOW) => act(action, asked(userId, { verified: verified.has(userId), now }));
const interactions = (type: string) => [...tables.interactions.values()].filter((row) => row.type === type);

beforeEach(() => {
    reset();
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
    for (const action of [null, 'like', [], { action: 'delete' }, { action: 'constructor' }]) await expect(as('leo', action)).rejects.toMatchObject(refused(400));
    await expect(as('leo', { action: 'like', shaderId: { $id: 'waves' }, liked: true })).rejects.toMatchObject(refused(404));
});
