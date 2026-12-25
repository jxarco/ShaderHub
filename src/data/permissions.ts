/**
 * Who can read and change each thing that is saved in Appwrite.
 * Only the function of the community changes something, so nobody has permission to write.
 * Access to a table is access to all its rows, so tables give none, and each row says who can read it.
 */

const ANYONE = 'any';
const user = (id: string) => `user:${id}`;
const allow = (action: 'read', role: string) => `${action}("${role}")`;

const read = (owners: string[]) => [...new Set(owners)].filter(Boolean).map((id) => allow('read', user(id)));

/** The row of a shader, the file with its code, and its picture. */
export const shaderPermissions = (author: string, isPublic: boolean) => (isPublic ? [allow('read', ANYONE)] : read([author]));

export const profilePermissions = (id: string, isPublic: boolean) => (isPublic ? [allow('read', ANYONE)] : read([id]));

/** Likes, comments and replies. What people say about a private shader is as private as the shader. */
export const interactionPermissions = (author: string, shader: { author: string; isPublic: boolean }) => (shader.isPublic ? [allow('read', ANYONE)] : read([author, shader.author]));

export const collectionPermissions = (author: string, isPublic: boolean) => (isPublic ? [allow('read', ANYONE)] : read([author]));

/** Textures, sounds and videos of the library. */
export const LIBRARY_PERMISSIONS = [allow('read', ANYONE)];

export const TABLE_PERMISSIONS = {
    shaders: [] as string[],
    users: [] as string[],
    interactions: [] as string[],
    collections: [] as string[],
    assets: LIBRARY_PERMISSIONS
};
export const BUCKET_PERMISSIONS: string[] = [];
