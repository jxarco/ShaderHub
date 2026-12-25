/**
 * Who can read and change each thing that is saved in Appwrite.
 * Shaders, likes, comments and profiles are only changed by the function of the community, so nobody else has permission to write them.
 * Access to a table is access to all its rows, so the table of collections only lets people add new ones, and each row says the rest.
 */

const ANYONE = 'any';
const SIGNED_IN = 'users';
const user = (id: string) => `user:${id}`;
const allow = (action: 'read' | 'create' | 'update' | 'delete', role: string) => `${action}("${role}")`;

/** Rows from before some fields existed can lack an owner. Nobody can change those. */
const change = (owner: string) => (owner ? [allow('update', user(owner)), allow('delete', user(owner))] : []);
const read = (owners: string[]) => [...new Set(owners)].filter(Boolean).map((id) => allow('read', user(id)));

/** The row of a shader, the file with its code, and its picture. */
export const shaderPermissions = (author: string, isPublic: boolean) => (isPublic ? [allow('read', ANYONE)] : read([author]));

export const profilePermissions = (id: string, isPublic: boolean) => (isPublic ? [allow('read', ANYONE)] : read([id]));

/** Likes, comments and replies. What people say about a private shader is as private as the shader. */
export const interactionPermissions = (author: string, shader: { author: string; isPublic: boolean }) => (shader.isPublic ? [allow('read', ANYONE)] : read([author, shader.author]));

export const collectionPermissions = (author: string) => [...read([author]), ...change(author)];

/** Textures, sounds and videos of the library. */
export const LIBRARY_PERMISSIONS = [allow('read', ANYONE)];

export const TABLE_PERMISSIONS = {
    shaders: [] as string[],
    users: [] as string[],
    interactions: [] as string[],
    collections: [allow('create', SIGNED_IN)],
    assets: LIBRARY_PERMISSIONS
};
export const BUCKET_PERMISSIONS: string[] = [];
