import type { Profile } from './profiles';

/** Of what is written, before turning it into rich text. */
export const COMMENT_LENGTH = 1000;

export interface Comment {
    id: string;
    author: { id: string; name: string; handle: string | null; avatar: string | null };
    /** Rich text. */
    text: string;
    createdAt: string;
}

export interface Thread extends Comment {
    replies: Comment[];
}

const text = (value: unknown) => (typeof value === 'string' ? value : '');

/** Newest comments first, and their replies in the order they were written. */
export function readThreads(rows: Record<string, unknown>[], profiles: Profile[]): Thread[] {
    const authors = new Map(profiles.map((profile) => [profile.id, profile]));
    const read = (row: Record<string, unknown>): Comment => {
        const author = authors.get(text(row.author_id));
        return {
            id: text(row.$id),
            author: { id: text(row.author_id), name: author?.name ?? 'Anonymous', handle: author?.isPublic ? author.handle : null, avatar: author?.avatar ?? null },
            text: text(row.text),
            createdAt: text(row.$createdAt)
        };
    };
    const oldestFirst = [...rows].sort((a, b) => text(a.$createdAt).localeCompare(text(b.$createdAt)));
    const replies = oldestFirst.filter((row) => row.type === 'comment-reply');
    return oldestFirst
        .filter((row) => row.type === 'comment')
        .reverse()
        .map((row) => ({ ...read(row), replies: replies.filter((reply) => reply.comment_id === row.$id).map(read) }));
}

export const countComments = (threads: Thread[]) => threads.reduce((total, { replies }) => total + 1 + replies.length, 0);
