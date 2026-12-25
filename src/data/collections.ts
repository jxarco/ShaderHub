import type { User } from './account';
import { DATABASE } from './appwrite';
import { ask } from './ask';
import { findPublicCollection, listCommunityShaders, listPublicCollections, type CommunityShader, type Row } from './community';
import { getConnection } from './connection';
import { listOwnShaders } from './own-shaders';

/** Lists of shaders with a name, from their author or from others. */
export interface Collection {
    id: string;
    name: string;
    authorId: string;
    /** Some of them can be private now, or deleted. */
    shaderIds: string[];
    isPublic: boolean;
}

const TABLE = { databaseId: DATABASE, tableId: 'collections' };
const PAGE = 100;
const text = (value: unknown) => (typeof value === 'string' ? value : '');

export const readCollection = (row: Row): Collection => ({
    id: text(row.$id),
    name: text(row.name) || 'Untitled collection',
    authorId: text(row.author_id),
    shaderIds: Array.isArray(row.shaders) ? row.shaders.filter((id) => typeof id === 'string') : [],
    // There is no other place that says it
    isPublic: Array.isArray(row.$permissions) && row.$permissions.includes('read("any")')
});

const byName = (a: Collection, b: Collection) => a.name.localeCompare(b.name);

/** The ones of someone, by name. Only their owner sees the private ones. */
export async function listCollections(authorId: string, own: boolean): Promise<Collection[]> {
    if (!own) return (await listPublicCollections(authorId)).map(readCollection).sort(byName);
    const { tables, Query } = await getConnection();
    const { rows } = await tables.listRows({ ...TABLE, queries: [Query.equal('author_id', authorId), Query.limit(PAGE)] });
    return rows.map((row) => readCollection(row)).sort(byName);
}

/** Null when it does not exist, or is private and from someone else. */
export async function findCollection(id: string, user: User | null): Promise<Collection | null> {
    if (!user) return findPublicCollection(id).then((row) => row && readCollection(row));
    const { tables } = await getConnection();
    try {
        return readCollection(await tables.getRow({ ...TABLE, rowId: id }));
    } catch (error) {
        if ((error as { code?: number }).code === 404) return null;
        throw error;
    }
}

/** What someone can see of some collections: the public shaders, and also the private ones when they are theirs. */
export async function loadShaders(user: User | null): Promise<Map<string, CommunityShader>> {
    const [shared, own] = await Promise.all([listCommunityShaders(), user ? listOwnShaders(user) : []]);
    return new Map([...shared, ...own].map((shader) => [shader.id, shader]));
}

export const shadersIn = ({ shaderIds }: Collection, shaders: Map<string, CommunityShader>) => shaderIds.map((id) => shaders.get(id)).filter((shader) => shader !== undefined);

export interface CollectionDetails {
    name: string;
    isPublic: boolean;
}

/** With a shader, it starts with it. */
export const createCollection = async (details: CollectionDetails, shaderId?: string) => readCollection((await ask({ action: 'create-collection', ...details, shaderId })).row);
export const changeCollection = async ({ id }: Collection, details: CollectionDetails) => readCollection((await ask({ action: 'change-collection', collectionId: id, ...details })).row);
export const collect = async ({ id }: Collection, shaderId: string, inside: boolean) => readCollection((await ask({ action: 'collect', collectionId: id, shaderId, inside })).row);
export const deleteCollection = ({ id }: Collection) => ask({ action: 'delete-collection', collectionId: id });

export const collectionPath = (id: string) => `/collection/${id}`;
export const countShaders = (count: number) => `${count} ${count === 1 ? 'shader' : 'shaders'}`;
