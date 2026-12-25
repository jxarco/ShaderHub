import { createHash, randomUUID } from 'node:crypto';
import { COMMENT_LENGTH } from '../../src/data/comments.ts';
import { interactionPermissions } from '../../src/data/permissions.ts';
import { writeRichText } from '../../src/format/rich-text.ts';
import { after, equal, Failure, limit, type Database, type Row } from './database.ts';

/**
 * What people do with the shaders of others. Nobody can change the rows of someone else, or say that they are someone else,
 * so all of it goes through here: this knows for sure who is asking, and can count, check and clean what belongs to others.
 */

export type Action =
    | { action: 'like'; shaderId: string; liked: boolean }
    /** An answer has the id of the comment that started the thread. */
    | { action: 'comment'; shaderId: string; text: string; threadId?: string }
    | { action: 'delete-comment'; commentId: string }
    | { action: 'view'; shaderId: string };

/** What each action answers when it ends well. */
export interface Answers {
    like: { likes: number };
    comment: { id: string };
    'delete-comment': object;
    view: object;
}

export interface Context {
    db: Database;
    /** Empty for someone without a session. */
    userId: string;
    isVerified: () => Promise<boolean>;
    now: number;
}

/** Why something cannot be done, to show to whoever tried. */
export class Refusal extends Error {
    status: number;
    constructor(status: number, problem: string) {
        super(problem);
        this.status = status;
    }
}

const MINUTE = 60_000;
export const LIMITS = {
    likes: { most: 60, time: 60 * MINUTE },
    comments: { most: 10, time: 10 * MINUTE }
};
const PAGE = 100;

const text = (value: unknown) => (typeof value === 'string' ? value : '');

function signedIn({ userId }: Context): string {
    if (!userId) throw new Refusal(401, 'Your session is over. Sign out, and sign in again.');
    return userId;
}

/** Private shaders do not exist for anyone but their author. */
async function findShader({ db, userId }: Context, id: unknown) {
    const row = text(id) ? await db.get('shaders', text(id)) : null;
    const author = text(row?.author_id);
    // Null means public: the first shaders were saved before there was a choice
    const isPublic = row?.public !== false;
    if (!row || !(isPublic || (userId && author === userId))) throw new Refusal(404, 'This shader is not here any more.');
    return { id: row.$id, author, isPublic };
}

async function countSince({ db, userId, now }: Context, types: string[], time: number): Promise<number> {
    const totals = await Promise.all(types.map((type) => db.list('interactions', [equal('author_id', userId), equal('type', type), after(now - time), limit(1)])));
    return totals.reduce((sum, { total }) => sum + total, 0);
}

/** The same person liking the same shader is always the same row, even from two tabs at once. */
const likeId = (shaderId: string, userId: string) => `like-${createHash('sha256').update(`${shaderId} ${userId}`).digest('hex').slice(0, 30)}`;

async function like(context: Context, shaderId: unknown, liked: boolean): Promise<Answers['like']> {
    const { db } = context;
    const userId = signedIn(context);
    const shader = await findShader(context, shaderId);
    const { rows } = await db.list('interactions', [equal('type', 'like'), equal('shader_id', shader.id), equal('author_id', userId), limit(PAGE)]);
    if (liked && !rows.length) {
        if ((await countSince(context, ['like'], LIMITS.likes.time)) >= LIMITS.likes.most) throw new Refusal(429, 'That is a lot of likes in a short time. Try again in a while.');
        await db.create('interactions', likeId(shader.id, userId), { type: 'like', shader_id: shader.id, author_id: userId }, interactionPermissions(userId, shader));
    }
    if (!liked) for (const row of rows) await db.remove('interactions', row.$id);
    // Counted again every time, so a mistake never lasts
    const { total: likes } = await db.list('interactions', [equal('type', 'like'), equal('shader_id', shader.id), limit(1)]);
    await db.update('shaders', shader.id, { like_count: likes });
    return { likes };
}

async function comment(context: Context, shaderId: unknown, written: string, threadId: string): Promise<Answers['comment']> {
    const { db } = context;
    const userId = signedIn(context);
    if (!written) throw new Refusal(400, 'Write something first.');
    if (written.length > COMMENT_LENGTH) throw new Refusal(400, `A comment has up to ${COMMENT_LENGTH} characters.`);
    const [shader, verified, profile, thread, recent] = await Promise.all([
        findShader(context, shaderId),
        context.isVerified(),
        db.list('users', [equal('user_id', userId), limit(1)]),
        threadId ? db.get('interactions', threadId) : null,
        countSince(context, ['comment', 'comment-reply'], LIMITS.comments.time)
    ]);
    if (!verified) throw new Refusal(403, 'Confirm your email first. You can ask for a new link in your account.');
    if (!profile.total) throw new Refusal(403, 'Choose your username first.');
    if (threadId && !(thread?.type === 'comment' && thread.shader_id === shader.id)) throw new Refusal(404, 'The comment you are answering is not here any more.');
    if (recent >= LIMITS.comments.most) throw new Refusal(429, 'That is a lot of comments in a short time. Try again in a few minutes.');
    const id = randomUUID().replaceAll('-', '');
    const data = { type: threadId ? 'comment-reply' : 'comment', shader_id: shader.id, author_id: userId, text: writeRichText(written), ...(threadId && { comment_id: threadId }) };
    await db.create('interactions', id, data, interactionPermissions(userId, shader)).catch((error: unknown) => {
        // Links and marks take more space once they are saved
        if (error instanceof Failure && error.status === 400) throw new Refusal(400, 'This comment is too long to be saved. Make it shorter.');
        throw error;
    });
    return { id };
}

async function deleteComment(context: Context, commentId: string): Promise<Answers['delete-comment']> {
    const { db } = context;
    const userId = signedIn(context);
    const row = commentId ? await db.get('interactions', commentId) : null;
    if (!row) return {};
    if (row.type !== 'comment' && row.type !== 'comment-reply') throw new Refusal(400, 'That is not a comment.');
    if (row.author_id !== userId) throw new Refusal(403, 'Only its author can delete a comment.');
    // The answers make no sense alone. They go first, so whatever is left if this stops halfway can still be seen and deleted
    if (row.type === 'comment') await removeAll(db, () => db.list('interactions', [equal('comment_id', row.$id), limit(PAGE)]));
    await db.remove('interactions', row.$id);
    return {};
}

async function removeAll(db: Database, find: () => Promise<{ rows: Row[] }>) {
    for (let { rows } = await find(); rows.length; { rows } = await find()) await Promise.all(rows.map(({ $id }) => db.remove('interactions', $id)));
}

/** Only an idea of how much it is seen: the browser decides when to say it, and nobody has to sign in. */
async function view(context: Context, shaderId: unknown): Promise<Answers['view']> {
    const shader = await findShader(context, shaderId);
    if (shader.isPublic) await context.db.increment('shaders', shader.id, 'view_count');
    return {};
}

/** Does what someone asks for. Anyone can call this with anything, so nothing in it is what it should be until it is checked. */
export async function act(asked: unknown, context: Context): Promise<Answers[Action['action']]> {
    const request = (typeof asked === 'object' && asked !== null ? asked : {}) as Record<string, unknown>;
    switch (request.action) {
        case 'like':
            return like(context, request.shaderId, request.liked === true);
        case 'comment':
            return comment(context, request.shaderId, text(request.text).trim(), text(request.threadId));
        case 'delete-comment':
            return deleteComment(context, text(request.commentId));
        case 'view':
            return view(context, request.shaderId);
        default:
            throw new Refusal(400, 'There is nothing like that to do here.');
    }
}
