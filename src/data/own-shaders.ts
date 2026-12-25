import type { Saved } from '../../functions/community/shaders';
import type { Project } from '@/format/project';
import { writeRichText } from '@/format/rich-text';
import type { User } from './account';
import { AccountError } from './account-error';
import { BUCKET, DATABASE, pictureName } from './appwrite';
import { ask, Refused } from './ask';
import { fileDataUrl, listAssets, listCommunityShaders, readSaved, readShader, type CommunityShader, type OpenedShader } from './community';
import { getConnection } from './connection';
import { MAX_CODE, type Details } from './details';
import { deleteProject, keepImages, localImages } from './local-projects';

/**
 * The shaders in the account of whoever is signed in. Each one is a row with what is told about it, a file with its
 * code, and a picture. The function of the community saves them, and only code goes up: the images of this browser never leave it.
 */

const TABLE = { databaseId: DATABASE, tableId: 'shaders' };
const FILES = { bucketId: BUCKET };
const PAGE = 100;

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

/** What goes to the account, which is not all that this browser knows about it. */
function codeOf({ base: _, updatedAt: __, ...project }: Project): string {
    const code = JSON.stringify(project);
    const size = new Blob([code]).size;
    if (size > MAX_CODE) throw new AccountError(`This shader has ${Math.ceil(size / 1024)} KB, and the most that can be saved is ${MAX_CODE / 1024} KB. A picture written inside of the code takes a lot of space.`);
    return code;
}

/** In base 64, because the function is asked with text. */
async function pictureOf(picture: Blob | null): Promise<string | null> {
    if (!picture) return null;
    const bytes = new Uint8Array(await picture.arrayBuffer());
    let binary = '';
    for (let from = 0; from < bytes.length; from += 0x8000) binary += String.fromCharCode(...bytes.subarray(from, from + 0x8000));
    return btoa(binary);
}

function read(user: User, { row, picture }: Saved): CommunityShader {
    listCommunityShaders.forget();
    return readShader(row, new Map(picture ? [[picture.name, { ...picture }]] : []), author(user));
}

/** Why this copy can only stay in this browser, or null. */
export async function copyProblem(user: User, { origin }: Project): Promise<string | null> {
    if (!origin) return null;
    const original = (await listCommunityShaders()).find(({ id }) => id === origin.id);
    if (!original || original.remixable || original.author.id === user.id) return null;
    return `${original.author.name} does not let others save copies of ${original.name}. Yours stays in this browser.`;
}

/** Saves a shader in the account for the first time. */
export async function createShader(user: User, project: Project, details: Details, picture: Blob | null): Promise<CommunityShader> {
    const shader = read(user, await ask({ action: 'create-shader', code: codeOf(project), picture: await pictureOf(picture), details }));
    keepImages(shader.id, localImages(project));
    return shader;
}

/** Someone changed it from somewhere else after it was opened here. */
export class ChangedElsewhere extends Error {}

/** Saves the new code of a shader that is already in the account. Null when it is not there any more, or belongs to someone else. */
export async function updateShader(user: User, project: Project, picture: Blob | null, overwrite = false): Promise<CommunityShader | null> {
    try {
        const shader = read(user, await ask({ action: 'update-shader', shaderId: project.id, base: project.base ?? '', overwrite, code: codeOf(project), picture: await pictureOf(picture) }));
        keepImages(project.id, localImages(project));
        return shader;
    } catch (error) {
        if (error instanceof Refused && error.status === 409) throw new ChangedElsewhere();
        if (error instanceof Refused && (error.status === 404 || error.status === 403)) return null;
        throw error;
    }
}

/** Changes what is told about a shader, and who can see it. */
export const updateDetails = async (user: User, { id }: CommunityShader, details: Details): Promise<CommunityShader> => read(user, await ask({ action: 'change-details', shaderId: id, details }));

/** For good, with its likes and comments: there is no way back. */
export async function deleteShader({ id }: CommunityShader) {
    await ask({ action: 'delete-shader', shaderId: id });
    keepImages(id, []);
    deleteProject(id);
    listCommunityShaders.forget();
}

/** The details of a shader as they are now. */
export const detailsOf = ({ name, description, tags, isPublic, remixable }: CommunityShader): Details => ({ name, description, tags, isPublic, remixable });

/** A description that was not touched keeps everything it had, even what cannot be written here. */
export const describe = (written: string, before: { source: string; editable: string }) => (written.trim() === before.editable.trim() ? before.source : writeRichText(written));
