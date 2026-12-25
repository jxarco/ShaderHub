import type { Project } from '@/format/project';
import { writeRichText } from '@/format/rich-text';
import { AccountError, type User } from './account';
import { BUCKET, DATABASE, pictureName } from './appwrite';
import { fileDataUrl, listAssets, listCommunityShaders, readSaved, readShader, type CommunityShader, type OpenedShader } from './community';
import { getConnection } from './connection';
import { deleteProject, keepImages, localImages } from './local-projects';
import { shaderPermissions } from './permissions';

/**
 * The shaders in the account of whoever is signed in. Each one is a row with what is told about it, a file with its
 * code, and a picture. Only code goes up: the images of this browser never leave it.
 */

const TABLE = { databaseId: DATABASE, tableId: 'shaders' };
const FILES = { bucketId: BUCKET };
const PAGE = 100;

/** Most shaders are under 30 KB. Something bigger has a picture written inside. */
const MAX_CODE = 128 * 1024;
export const MAX_TAGS = 5;
const MAX_TAG = 24;

/** What its author tells about a shader. */
export interface Details {
    name: string;
    /** Rich text. */
    description: string;
    tags: string[];
    isPublic: boolean;
    remixable: boolean;
}

export const NEW_DETAILS: Omit<Details, 'name'> = { description: '', tags: [], isPublic: false, remixable: true };

/** From what someone writes, separated by commas. */
export function readTags(written: string): string[] {
    const tags = written.split(',').map((tag) => tag.trim().replace(/^#\s*/, '').slice(0, MAX_TAG));
    return [...new Set(tags.filter(Boolean))].slice(0, MAX_TAGS);
}

type Row = Record<string, unknown> & { $id: string };

const author = ({ name, profile }: User) => ({ name, handle: profile?.handle ?? '', isPublic: profile?.isPublic ?? false });

/** The pictures of some shaders, by name. */
async function findPictures(ids: string[]): Promise<Map<string, Row>> {
    if (!ids.length) return new Map();
    const { storage, Query } = await getConnection();
    const { files } = await storage.listFiles({ ...FILES, queries: [Query.equal('name', ids.map(pictureName)), Query.limit(PAGE)] });
    return new Map(files.map((file) => [file.name, file as unknown as Row]));
}

/** All of them, also the private ones, newest first. */
export async function listOwnShaders(user: User): Promise<CommunityShader[]> {
    const { tables, Query } = await getConnection();
    const found: CommunityShader[] = [];
    for (;;) {
        const { rows, total } = await tables.listRows({ ...TABLE, queries: [Query.equal('author_id', user.id), Query.orderDesc('$createdAt'), Query.limit(PAGE), Query.offset(found.length)] });
        const pictures = await findPictures(rows.map(({ $id }) => $id));
        found.push(...rows.map((row) => readShader(row, pictures, author(user))));
        if (!rows.length || found.length >= total) return found;
    }
}

/** Null when it does not exist, or belongs to someone else. */
export async function findOwnShader(user: User, id: string): Promise<CommunityShader | null> {
    const { tables } = await getConnection();
    try {
        const [row, pictures] = await Promise.all([tables.getRow({ ...TABLE, rowId: id }), findPictures([id])]);
        return row.author_id === user.id ? readShader(row, pictures, author(user)) : null;
    } catch (error) {
        if ((error as { code?: number }).code === 404) return null;
        throw error;
    }
}

/** Reads a file with the session, because it can be private. */
async function readFile(id: string, type: 'text' | 'arrayBuffer') {
    const { client } = await getConnection();
    return client.call('get', new URL(fileDataUrl(id)), {}, {}, type);
}

export async function openOwnShader(user: User, id: string): Promise<OpenedShader | null> {
    const shader = await findOwnShader(user, id);
    if (!shader) return null;
    const [code, assets] = await Promise.all([readFile(shader.fileId, 'text'), listAssets()]);
    const project = readSaved(JSON.parse(code as string), shader, assets);
    return project && { shader, project: { ...project, base: shader.fileId }, own: true };
}

/** The address of a picture that only its author can see. It has to be revoked after using it. */
export async function readPicture(pictureId: string): Promise<string> {
    return URL.createObjectURL(new Blob([(await readFile(pictureId, 'arrayBuffer')) as ArrayBuffer], { type: 'image/png' }));
}

async function uploadCode({ base: _, updatedAt: __, ...project }: Project, permissions: string[]): Promise<string> {
    const code = JSON.stringify(project);
    const size = new Blob([code]).size;
    if (size > MAX_CODE) throw new AccountError(`This shader has ${Math.ceil(size / 1024)} KB, and the most that can be saved is ${MAX_CODE / 1024} KB. A picture written inside of the code takes a lot of space.`);
    const { storage, ID } = await getConnection();
    const file = new File([code], 'shader.json', { type: 'application/json' });
    return (await storage.createFile({ ...FILES, fileId: ID.unique(), file, permissions })).$id;
}

/** What is left over does not change what anyone sees, so it can stay when it cannot be deleted. */
async function deleteFiles(ids: string[]) {
    const { storage } = await getConnection();
    await Promise.allSettled(ids.map((fileId) => storage.deleteFile({ ...FILES, fileId })));
}

/** Without a picture, a shader is still a shader. */
async function uploadPicture(id: string, picture: Blob | null, permissions: string[]) {
    if (!picture) return;
    try {
        const { storage, ID } = await getConnection();
        const before = (await findPictures([id])).get(pictureName(id));
        await storage.createFile({ ...FILES, fileId: ID.unique(), file: new File([picture], pictureName(id), { type: 'image/png' }), permissions });
        if (before) await deleteFiles([before.$id]);
    } catch {
        // The next time it is saved
    }
}

const backend = ({ language }: Project) => (language === 'glsl' ? 'webgl' : 'webgpu');

/** Why this copy can only stay in this browser, or null. */
export async function copyProblem(user: User, { origin }: Project): Promise<string | null> {
    if (!origin) return null;
    const original = (await listCommunityShaders()).find(({ id }) => id === origin.id);
    if (!original || original.remixable || original.author.id === user.id) return null;
    return `${original.author.name} does not let others save copies of ${original.name}. Yours stays in this browser.`;
}

/** Saves a shader in the account for the first time. */
export async function createShader(user: User, project: Project, details: Details, picture: Blob | null): Promise<CommunityShader> {
    const { tables, ID } = await getConnection();
    const permissions = shaderPermissions(user.id, details.isPublic);
    const rowId = ID.unique();
    const fileId = await uploadCode({ ...project, id: rowId, name: details.name }, permissions);
    const data = {
        ...columns(details),
        author_id: user.id,
        author_name: user.name,
        file_id: fileId,
        like_count: 0,
        backend: backend(project),
        ...(project.origin && { original_id: project.origin.id })
    };
    const row = await tables.createRow({ ...TABLE, rowId, data, permissions }).catch(async (error: unknown) => {
        await deleteFiles([fileId]);
        throw error;
    });
    await uploadPicture(rowId, picture, permissions);
    keepImages(rowId, localImages(project));
    listCommunityShaders.forget();
    return readShader(row, await findPictures([rowId]).catch(() => new Map()), author(user));
}

/** Someone changed it from somewhere else after it was opened here. */
export class ChangedElsewhere extends Error {}

/** Saves the new code of a shader that is already in the account. The old one is deleted at the end, so nothing is lost halfway. */
export async function updateShader(user: User, project: Project, picture: Blob | null, overwrite = false): Promise<CommunityShader | null> {
    const before = await findOwnShader(user, project.id);
    if (!before) return null;
    if (before.fileId !== project.base && !overwrite) throw new ChangedElsewhere();
    const { tables } = await getConnection();
    const permissions = shaderPermissions(user.id, before.isPublic);
    const fileId = await uploadCode(project, permissions);
    const row = await tables.updateRow({ ...TABLE, rowId: project.id, data: { file_id: fileId, name: project.name || 'Untitled shader', backend: backend(project) } }).catch(async (error: unknown) => {
        await deleteFiles([fileId]);
        throw error;
    });
    await Promise.all([deleteFiles([before.fileId]), uploadPicture(project.id, picture, permissions)]);
    keepImages(project.id, localImages(project));
    listCommunityShaders.forget();
    return readShader(row, await findPictures([project.id]).catch(() => new Map()), author(user));
}

const columns = ({ name, description, tags, isPublic, remixable }: Details) => ({ name: name.trim() || 'Untitled shader', description, tags, public: isPublic, remixable });

/** Changes what is told about a shader, and who can see it. */
export async function updateDetails(user: User, shader: CommunityShader, details: Details): Promise<CommunityShader> {
    const { tables, storage } = await getConnection();
    const permissions = shaderPermissions(user.id, details.isPublic);
    const fileIds = [shader.fileId, ...(shader.pictureId ? [shader.pictureId] : [])];
    const updateFiles = () => Promise.all(fileIds.map((fileId) => storage.updateFile({ ...FILES, fileId, permissions })));
    const updateRow = () => tables.updateRow({ ...TABLE, rowId: shader.id, data: columns(details), permissions });
    const visibility = shader.isPublic !== details.isPublic;
    // Something public always has its code, and something private is never listed: if it stops halfway, it can be repeated
    if (visibility && details.isPublic) await updateFiles();
    const row = await updateRow();
    if (visibility && !details.isPublic) await updateFiles();
    listCommunityShaders.forget();
    const pictures = await findPictures([shader.id]).catch(() => new Map<string, Row>());
    return readShader(row, pictures, author(user));
}

/** For good: there is no way back. */
export async function deleteShader(shader: CommunityShader) {
    const { tables } = await getConnection();
    await tables.deleteRow({ ...TABLE, rowId: shader.id });
    await deleteFiles([shader.fileId, ...(shader.pictureId ? [shader.pictureId] : [])]);
    keepImages(shader.id, []);
    deleteProject(shader.id);
    listCommunityShaders.forget();
}

/** The details of a shader as they are now. */
export const detailsOf = ({ name, description, tags, isPublic, remixable }: CommunityShader): Details => ({ name, description, tags, isPublic, remixable });

/** A description that was not touched keeps everything it had, even what cannot be written here. */
export const describe = (written: string, before: { source: string; editable: string }) => (written.trim() === before.editable.trim() ? before.source : writeRichText(written));
