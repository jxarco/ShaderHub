import { expect, it } from 'vitest';
import { countComments, readThreads } from './comments';
import type { Profile } from './profiles';

const profile = (id: string, isPublic: boolean): Profile => ({ id, handle: `${id}_cg`, name: id, bio: '', avatar: null, isPublic });
const row = (id: string, day: number, changes = {}) => ({ $id: id, type: 'comment', author_id: 'ana', text: id, $createdAt: `2026-01-0${day}`, ...changes });

const threads = readThreads(
    [
        row('late reply', 5, { type: 'comment-reply', comment_id: 'old' }),
        row('new', 4, { author_id: 'leo' }),
        row('early reply', 2, { type: 'comment-reply', comment_id: 'old', author_id: 'gone' }),
        row('old', 1),
        row('reply to a deleted comment', 3, { type: 'comment-reply', comment_id: 'nothing' })
    ],
    [profile('ana', true), profile('leo', false)]
);

it('puts new comments first and replies in order', () => {
    expect(threads.map(({ id, replies }) => [id, replies.map(({ id }) => id)])).toEqual([
        ['new', []],
        ['old', ['early reply', 'late reply']]
    ]);
    expect(countComments(threads)).toBe(4);
});

it('only links to public profiles', () => {
    expect(threads[1].author).toEqual({ id: 'ana', name: 'ana', handle: 'ana_cg', avatar: null });
    expect(threads[0].author).toEqual({ id: 'leo', name: 'leo', handle: null, avatar: null });
    expect(threads[1].replies[0].author).toEqual({ id: 'gone', name: 'Anonymous', handle: null, avatar: null });
});
