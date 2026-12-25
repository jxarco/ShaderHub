import { createHash } from 'node:crypto';
import { COMMENT_LENGTH } from '../../src/data/comments.ts';
import type { Details } from '../../src/data/details.ts';
import { interactionPermissions } from '../../src/data/permissions.ts';
import type { AvatarChoice } from '../../src/data/profiles.ts';
import { writeRichText } from '../../src/format/rich-text.ts';
import { changeCollection, collect, createCollection, deleteCollection, type SavedCollection } from './collections.ts';
import { countSince, findShader, newId, PAGE, Refusal, removeAll, signedIn, text, type Context } from './context.ts';
import { equal, Failure, limit } from './database.ts';
import { changeProfile, createProfile, type SavedProfile } from './profiles.ts';
import { changeDetails, createShader, deleteShader, updateShader, type Saved } from './shaders.ts';

/**
 * Everything that people do here. Browsers can only read, and all the changes go through here: this knows for sure
 * who is asking, and can check, count, and clean what belongs to others.
 */

export type Action =
    | { action: 'like'; shaderId: string; liked: boolean }
    /** An answer has the id of the comment that started the thread. */
    | { action: 'comment'; shaderId: string; text: string; threadId?: string }
    | { action: 'delete-comment'; commentId: string }
    | { action: 'view'; shaderId: string }
    /** `code` is the project as it is saved, and `picture` is a PNG in base 64. */
    | { action: 'create-shader'; code: string; picture: string | null; details: Details }
    /** `base` is the file with the version that it comes from. */
    | { action: 'update-shader'; shaderId: string; base: string; overwrite: boolean; code: string; picture: string | null }
    | { action: 'change-details'; shaderId: string; details: Details }
    | { action: 'delete-shader'; shaderId: string }
    | { action: 'create-profile'; handle: string; name: string }
    /** Without an avatar, it keeps the one there is. Null takes it away. */
    | { action: 'change-profile'; name: string; bio: string; avatar?: AvatarChoice | null; isPublic: boolean }
    /** With a shader, it starts with it. */
    | { action: 'create-collection'; name: string; isPublic: boolean; shaderId?: string }
    | { action: 'change-collection'; collectionId: string; name: string; isPublic: boolean }
    | { action: 'collect'; collectionId: string; shaderId: string; inside: boolean }
    | { action: 'delete-collection'; collectionId: string };

/** What each action answers when it ends well. */
export interface Answers {
    like: { likes: number };
    comment: { id: string };
    'delete-comment': object;
    view: object;
    'create-shader': Saved;
    'update-shader': Saved;
    'change-details': Saved;
    'delete-shader': object;
    'create-profile': SavedProfile;
    'change-profile': SavedProfile;
    'create-collection': SavedCollection;
    'change-collection': SavedCollection;
    collect: SavedCollection;
    'delete-collection': object;
}

const MINUTE = 60_000;
export const LIMITS = {
    likes: { most: 60, time: 60 * MINUTE },
    comments: { most: 10, time: 10 * MINUTE }
};

/** The same person liking the same shader is always the same row, even from two tabs at once. */
const likeId = (shaderId: string, userId: string) => `like-${createHash('sha256').update(`${shaderId} ${userId}`).digest('hex').slice(0, 30)}`;

async function like(context: Context, shaderId: unknown, liked: boolean): Promise<Answers['like']> {
    const { db } = context;
    const userId = signedIn(context);
    const shader = await findShader(context, shaderId);
    const { rows } = await db.list('interactions', [equal('type', 'like'), equal('shader_id', shader.id), equal('author_id', userId), limit(PAGE)]);
    if (liked && !rows.length) {
        if ((await countSince(context, 'interactions', ['like'], LIMITS.likes.time)) >= LIMITS.likes.most) throw new Refusal(429, 'That is a lot of likes in a short time. Try again in a while.');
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
    const [shader, { verified }, profile, thread, recent] = await Promise.all([
        findShader(context, shaderId),
        context.account(),
        db.list('users', [equal('user_id', userId), limit(1)]),
        threadId ? db.get('interactions', threadId) : null,
        countSince(context, 'interactions', ['comment', 'comment-reply'], LIMITS.comments.time)
    ]);
    if (!verified) throw new Refusal(403, 'Confirm your email first. You can ask for a new link in your account.');
    if (!profile.total) throw new Refusal(403, 'Choose your username first.');
    if (threadId && !(thread?.type === 'comment' && thread.shader_id === shader.id)) throw new Refusal(404, 'The comment you are answering is not here any more.');
    if (recent >= LIMITS.comments.most) throw new Refusal(429, 'That is a lot of comments in a short time. Try again in a few minutes.');
    const id = newId();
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
        case 'create-shader':
            return createShader(context, request);
        case 'update-shader':
            return updateShader(context, request);
        case 'change-details':
            return changeDetails(context, request);
        case 'delete-shader':
            return deleteShader(context, request.shaderId);
        case 'create-profile':
            return createProfile(context, request);
        case 'change-profile':
            return changeProfile(context, request);
        case 'create-collection':
            return createCollection(context, request);
        case 'change-collection':
            return changeCollection(context, request);
        case 'collect':
            return collect(context, request);
        case 'delete-collection':
            return deleteCollection(context, request.collectionId);
        default:
            throw new Refusal(400, 'There is nothing like that to do here.');
    }
}
