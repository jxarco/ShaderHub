import { COLLECTION_LIMITS, COLLECTION_NAME_LENGTH } from '../../src/data/collection-limits.ts';
import { collectionPermissions } from '../../src/data/permissions.ts';
import { checkEmail, findShader, newId, Refusal, signedIn, text, type Context } from './context.ts';
import { equal, limit, type Row } from './database.ts';

/** Lists of shaders with a name. There is no column for who sees one: that is what its permissions say. */

type Asked = Record<string, unknown>;

export interface SavedCollection {
    row: Row;
}

function readName(name: unknown): string {
    const clean = text(name).trim().slice(0, COLLECTION_NAME_LENGTH);
    if (!clean) throw new Refusal(400, 'Give it a name.');
    return clean;
}

const isPublic = ({ $permissions }: Row) => $permissions.includes('read("any")');
export const shadersOf = ({ shaders }: Row) => (Array.isArray(shaders) ? shaders.filter((id) => typeof id === 'string') : []);

/** The ones of others do not exist, even the public ones: nobody can change them. */
async function findOwn(context: Context, id: unknown): Promise<Row> {
    const userId = signedIn(context);
    const row = text(id) ? await context.db.get('collections', text(id)) : null;
    if (row?.author_id !== userId) throw new Refusal(404, 'This collection is not here any more.');
    return row;
}

/** With a shader, it starts with it. */
export async function createCollection(context: Context, asked: Asked): Promise<SavedCollection> {
    const { db } = context;
    const userId = signedIn(context);
    const name = readName(asked.name);
    const [{ total }, shader] = await Promise.all([db.list('collections', [equal('author_id', userId), limit(1)]), asked.shaderId === undefined ? null : findShader(context, asked.shaderId)]);
    if (total >= COLLECTION_LIMITS.collections) throw new Refusal(403, `An account has up to ${COLLECTION_LIMITS.collections} collections.`);
    if (asked.isPublic === true) await checkEmail(context, 'a collection');
    const row = await db.create('collections', newId(), { name, author_id: userId, shaders: shader ? [shader.id] : [] }, collectionPermissions(userId, asked.isPublic === true));
    if (!row) throw new Error('There was already a collection with a new id');
    return { row };
}

export async function changeCollection(context: Context, asked: Asked): Promise<SavedCollection> {
    const row = await findOwn(context, asked.collectionId);
    const name = readName(asked.name);
    if (asked.isPublic === true && !isPublic(row)) await checkEmail(context, 'a collection');
    return { row: await context.db.update('collections', row.$id, { name }, collectionPermissions(context.userId, asked.isPublic === true)) };
}

/** Puts a shader in a collection, or takes it out. What is there already, or is not, stays the same. */
export async function collect(context: Context, { collectionId, shaderId, inside }: Asked): Promise<SavedCollection> {
    const row = await findOwn(context, collectionId);
    const before = shadersOf(row);
    let shaders = before.filter((id) => id !== shaderId);
    if (inside === true) {
        const { id } = await findShader(context, shaderId);
        if (before.includes(id)) return { row };
        if (before.length >= COLLECTION_LIMITS.shaders) throw new Refusal(403, `A collection has up to ${COLLECTION_LIMITS.shaders} shaders.`);
        shaders = [...before, id];
    }
    return { row: await context.db.update('collections', row.$id, { shaders }) };
}

export async function deleteCollection(context: Context, collectionId: unknown): Promise<object> {
    const { $id } = await findOwn(context, collectionId);
    await context.db.remove('collections', $id);
    return {};
}
