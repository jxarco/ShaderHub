import type { Action, Answers } from '../../functions/community/actions';
import { AccountError } from './account';
import { DATABASE, ENDPOINT, FUNCTION, PROJECT } from './appwrite';
import { listComments as listPublicComments, listCommunityShaders, listProfiles, type CommunityShader } from './community';
import { readThreads, type Thread } from './comments';
import { getConnection } from './connection';

/**
 * Likes, comments and views. They change things that belong to others, which a browser has no permission to do:
 * a function inside Appwrite does it, in functions/community. Reading them needs nothing special.
 */

type Asked<Name extends Action['action']> = Extract<Action, { action: Name }>;

async function ask<Name extends Action['action']>(action: Asked<Name>): Promise<Answers[Name]> {
    const { functions } = await getConnection();
    const { responseStatusCode: status, responseBody } = await functions.createExecution({ functionId: FUNCTION, body: JSON.stringify(action) }).catch((error: unknown) => {
        // The one that is missing is the function, not what it was asked for
        throw (error as { code?: unknown }).code === 404 ? Object.assign(new Error('There is no function'), { code: 503 }) : error;
    });
    if (status === 200) return JSON.parse(responseBody) as Answers[Name];
    if (status >= 400 && status < 500) throw new AccountError((JSON.parse(responseBody) as { problem: string }).problem);
    throw Object.assign(new Error(`The function answered ${status}`), { code: 500 });
}

const ROWS = { databaseId: DATABASE, tableId: 'interactions' };

export async function isLiked(userId: string, shaderId: string): Promise<boolean> {
    const { tables, Query } = await getConnection();
    const { total } = await tables.listRows({ ...ROWS, queries: [Query.equal('type', 'like'), Query.equal('shader_id', shaderId), Query.equal('author_id', userId), Query.limit(1)] });
    return total > 0;
}

/** Gives how many people like it now. */
export async function setLiked(shaderId: string, liked: boolean): Promise<number> {
    const { likes } = await ask({ action: 'like', shaderId, liked });
    listCommunityShaders.forget();
    return likes;
}

/** The ones of a private shader can only be read by who wrote them, and by its author. */
export async function listComments({ id, isPublic }: Pick<CommunityShader, 'id' | 'isPublic'>): Promise<Thread[]> {
    if (isPublic) return listPublicComments(id);
    const { tables, Query } = await getConnection();
    const [{ rows }, profiles] = await Promise.all([tables.listRows({ ...ROWS, queries: [Query.equal('shader_id', id), Query.equal('type', ['comment', 'comment-reply']), Query.limit(500)] }), listProfiles()]);
    return readThreads(rows, profiles);
}

export const comment = (shaderId: string, text: string, threadId?: string) => ask({ action: 'comment', shaderId, text, threadId });
export const deleteComment = (commentId: string) => ask({ action: 'delete-comment', commentId });

/** Opening the same shader again soon is not another view. */
const VIEW_AGAIN = 60 * 60 * 1000;

/** Says that someone has opened a public shader. Whether it is counted or not, they do not have to know. */
export function recordView(shaderId: string) {
    const key = `shaderhub:viewed:${shaderId}`;
    try {
        if (Date.now() - Number(localStorage.getItem(key)) < VIEW_AGAIN) return;
        localStorage.setItem(key, String(Date.now()));
    } catch {
        // Without a place to remember it, it would be counted every time
        return;
    }
    const action: Action = { action: 'view', shaderId };
    // Without the SDK, which visitors do not download, and without waiting for it
    void fetch(`${ENDPOINT}/functions/${FUNCTION}/executions`, {
        method: 'POST',
        headers: { 'X-Appwrite-Project': PROJECT, 'Content-Type': 'application/json' },
        body: JSON.stringify({ body: JSON.stringify(action), async: true })
    }).catch(() => {});
}
