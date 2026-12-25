import type { Action } from '../../functions/community/actions';
import { DATABASE, ENDPOINT, FUNCTION, PROJECT } from './appwrite';
import { ask } from './ask';
import { listComments as listPublicComments, listCommunityShaders, listProfiles, type CommunityShader } from './community';
import { readThreads, type Thread } from './comments';
import { getConnection } from './connection';

/** Likes, comments and views. The function of the community changes them, and reading them needs nothing special. */

const ROWS = { databaseId: DATABASE, tableId: 'interactions' };
const PAGE = 100;

export async function isLiked(userId: string, shaderId: string): Promise<boolean> {
    const { tables, Query } = await getConnection();
    const { total } = await tables.listRows({ ...ROWS, queries: [Query.equal('type', 'like'), Query.equal('shader_id', shaderId), Query.equal('author_id', userId), Query.limit(1)] });
    return total > 0;
}

/** The public shaders that someone likes, the last one first. */
export async function listLiked(userId: string): Promise<CommunityShader[]> {
    const { tables, Query } = await getConnection();
    const ids: string[] = [];
    for (;;) {
        const { rows, total } = await tables.listRows({ ...ROWS, queries: [Query.equal('type', 'like'), Query.equal('author_id', userId), Query.orderDesc('$createdAt'), Query.limit(PAGE), Query.offset(ids.length)] });
        ids.push(...rows.map((row) => String(row.shader_id)));
        if (!rows.length || ids.length >= total) break;
    }
    const shaders = new Map((await listCommunityShaders()).map((shader) => [shader.id, shader]));
    return ids.map((id) => shaders.get(id)).filter((shader) => shader !== undefined);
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
