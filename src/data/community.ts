import { parseProject, type Language, type Project } from '@/format/project';
import { readV1, type V1Asset } from '@/format/v1';
import { BUCKET, DATABASE, ENDPOINT, PICTURE_PREFIX, pictureName, PROJECT } from './appwrite';
import { readThreads, type Thread } from './comments';
import { readProfile, type Profile } from './profiles';

/**
 * The shaders of the community, stored in Appwrite by the first version of ShaderHub.
 * Everything here only reads: plain GET requests, without the session of whoever is signed in.
 */

const PAGE = 100;

export interface CommunityShader {
    id: string;
    name: string;
    /** Rich text. */
    description: string;
    /** Without a handle there is no page about them to open. */
    author: { id: string; name: string; handle: string | null };
    language: Language;
    tags: string[];
    likes: number;
    views: number;
    createdAt: string;
    /** The address of the picture its author saved with it. Nobody can read the one of a private shader without a session. */
    picture: string | null;
    pictureId: string | null;
    isPublic: boolean;
    /** Whether others can save their own version in their account. */
    remixable: boolean;
    /** The file with its code. */
    fileId: string;
}

interface Query {
    method: string;
    attribute?: string;
    values?: unknown[];
}

export type Row = Record<string, unknown>;

async function get(path: string, queries: Query[] = []): Promise<unknown> {
    const search = new URLSearchParams(queries.map((query, i) => [`queries[${i}]`, JSON.stringify(query)]));
    const response = await fetch(`${ENDPOINT}${path}?${search}`, { headers: { 'X-Appwrite-Project': PROJECT } });
    if (!response.ok) throw new Error(`Appwrite answered ${response.status}`);
    return response.json();
}

/** Every row of a list, however many requests that takes. */
async function getAll(path: string, key: 'documents' | 'files', queries: Query[]): Promise<Row[]> {
    const rows: Row[] = [];
    for (;;) {
        const page = (await get(path, [...queries, { method: 'limit', values: [PAGE] }, { method: 'offset', values: [rows.length] }])) as Record<string, unknown>;
        const found = page[key] as Row[];
        rows.push(...found);
        if (!found.length || rows.length >= Number(page.total)) return rows;
    }
}

const documents = (collection: string) => `/databases/${DATABASE}/collections/${collection}/documents`;
const text = (value: unknown) => (typeof value === 'string' ? value : '');
const count = (value: unknown) => (typeof value === 'number' ? value : 0);

/** To show a file, such as a picture. */
export const fileUrl = (id: string) => `${ENDPOINT}/storage/buckets/${BUCKET}/files/${encodeURIComponent(id)}/view?project=${PROJECT}`;

/**
 * To read a file with fetch. Appwrite allows only the site that asks, but lets browsers keep that answer for weeks
 * and give it to any other site, which then cannot read it. With an address for each site, they never share one.
 */
export const fileDataUrl = (id: string) => `${fileUrl(id)}&site=${encodeURIComponent(location.origin)}`;

const PUBLIC: Query = {
    method: 'or',
    // Null means public: the first shaders were saved before there was a choice
    values: [
        { method: 'equal', attribute: 'public', values: [true] },
        { method: 'isNull', attribute: 'public' }
    ]
};

/** Asks once per visit, or until it is told to forget. A failed attempt can be repeated. */
function once<T>(load: () => Promise<T>) {
    let result: Promise<T> | null = null;
    const get = () => {
        result ??= load().catch((error: unknown) => {
            result = null;
            throw error;
        });
        return result;
    };
    return Object.assign(get, {
        forget: () => void (result = null),
        /** What was already asked for, or null. */
        asked: () => result
    });
}

const PROFILE_FIELDS: Query = { method: 'select', values: ['user_id', 'user_name', 'display_name', 'description', 'avatar', 'public'] };

export const listProfiles = once(async () => {
    const rows = await getAll(documents('users'), 'documents', [PROFILE_FIELDS]);
    return rows.map((row) => readProfile(row));
});

/** `files` are the pictures it can have. */
export function readShader(row: Row, files: Map<string, Row>, author: Pick<Profile, 'name' | 'handle' | 'isPublic'> | undefined): CommunityShader {
    const id = text(row.$id);
    const authorId = text(row.author_id);
    const file = files.get(pictureName(id));
    const pictureId = file ? text(file.$id) : null;
    // Null means yes in both: the first shaders were saved before there was a choice
    const isPublic = row.public !== false;
    return {
        id,
        name: text(row.name) || 'Untitled shader',
        description: text(row.description),
        author: { id: authorId, name: author?.name || text(row.author_name) || 'Anonymous', handle: author?.isPublic ? author.handle : null },
        language: row.backend === 'webgl' ? 'glsl' : 'wgsl',
        tags: Array.isArray(row.tags) ? row.tags.filter((tag) => typeof tag === 'string') : [],
        likes: count(row.like_count),
        views: count(row.view_count),
        createdAt: text(row.$createdAt),
        picture: pictureId && isPublic ? fileUrl(pictureId) : null,
        pictureId,
        isPublic,
        remixable: row.remixable !== false,
        fileId: text(row.file_id)
    };
}

export const listCommunityShaders = once(async (): Promise<CommunityShader[]> => {
    const [rows, files, profiles] = await Promise.all([
        getAll(documents('shaders'), 'documents', [PUBLIC]),
        getAll(`/storage/buckets/${BUCKET}/files`, 'files', [{ method: 'startsWith', attribute: 'name', values: [PICTURE_PREFIX] }]),
        listProfiles()
    ]);
    const pictures = new Map(files.map((file) => [text(file.name), file]));
    const authors = new Map(profiles.map((profile) => [profile.id, profile]));
    return rows.map((row) => readShader(row, pictures, authors.get(text(row.author_id))));
});

async function findPictureFile(id: string): Promise<Row | null> {
    const name: Query = { method: 'equal', attribute: 'name', values: [pictureName(id)] };
    const { files } = (await get(`/storage/buckets/${BUCKET}/files`, [name, { method: 'limit', values: [1] }])) as { files: Row[] };
    return files[0] ?? null;
}

const shaderPictures = new Map<string, Promise<string | null>>();

/** The address of the picture of a public shader, without asking for all of them. Null when there is none. */
export function findShaderPicture(id: string): Promise<string | null> {
    let picture = shaderPictures.get(id);
    if (!picture) {
        picture = findPictureFile(id).then((file) => file && fileUrl(text(file.$id)));
        shaderPictures.set(id, picture);
        picture.catch(() => shaderPictures.delete(id));
    }
    return picture;
}

/** What people say about a public shader. Asked again every time, because it is a conversation. */
export async function listComments(shaderId: string): Promise<Thread[]> {
    const [rows, profiles] = await Promise.all([getAll(documents('interactions'), 'documents', commentsOf(shaderId)), listProfiles()]);
    return readThreads(rows, profiles);
}

const commentsOf = (shaderId: string): Query[] => [
    { method: 'equal', attribute: 'shader_id', values: [shaderId] },
    { method: 'equal', attribute: 'type', values: ['comment', 'comment-reply'] }
];

/** The public collections of someone, as they are saved. */
export const listPublicCollections = (authorId: string) => getAll(documents('collections'), 'documents', [{ method: 'equal', attribute: 'author_id', values: [authorId] }]);

/** Null when it does not exist, or is private. */
export async function findPublicCollection(id: string): Promise<Row | null> {
    const [row] = await getAll(documents('collections'), 'documents', [{ method: 'equal', attribute: '$id', values: [id] }]);
    return row ?? null;
}

/** Textures, sounds, videos and cubemaps that shaders can use. */
export const listAssets = once(async (): Promise<V1Asset[]> => {
    const rows = await getAll(documents('assets'), 'documents', []);
    // Some previews are files of the old site, not of the storage
    return rows.map((row) => ({ fileId: text(row.file_id), url: text(row.resource_url) || undefined, name: text(row.name), category: text(row.category), preview: /^\w+$/.test(text(row.preview)) ? text(row.preview) : undefined }));
});

export interface OpenedShader {
    shader: CommunityShader;
    project: Project;
    /** Whoever opened it is its author, so it is changed in place. */
    own?: boolean;
}

/** The file of a shader, from any version. What its row says wins. */
export function readSaved(file: unknown, shader: CommunityShader, assets: V1Asset[]): Project | null {
    const current = parseProject(typeof file === 'object' && file !== null ? { ...file, id: shader.id, name: shader.name } : null);
    return current ?? readV1(file, shader, assets);
}

/** Null when there is no public shader with this id. The list of all of them is only used if it is already here. */
async function findCommunityShader(id: string): Promise<CommunityShader | null> {
    const list = await listCommunityShaders.asked()?.catch(() => null);
    if (list) return list.find((shader) => shader.id === id) ?? null;
    const [[row], file] = await Promise.all([
        getAll(documents('shaders'), 'documents', [{ method: 'equal', attribute: '$id', values: [id] }, PUBLIC]),
        // It can be shown without its picture
        findPictureFile(id).catch(() => null)
    ]);
    if (!row) return null;
    const [author] = await getAll(documents('users'), 'documents', [{ method: 'equal', attribute: 'user_id', values: [text(row.author_id)] }, PROFILE_FIELDS]);
    return readShader(row, new Map(file && [[pictureName(id), file]]), author && readProfile(author));
}

/** Null when there is no public shader with this id. */
export async function openCommunityShader(id: string): Promise<OpenedShader | null> {
    const assetsAsked = listAssets();
    // It is only a problem for a shader that exists
    assetsAsked.catch(() => {});
    const shader = await findCommunityShader(id);
    if (!shader) return null;
    const [response, assets] = await Promise.all([fetch(fileDataUrl(shader.fileId)), assetsAsked]);
    if (!response.ok) throw new Error(`Appwrite answered ${response.status}`);
    const project = readSaved(await response.json(), shader, assets);
    return project && { shader, project };
}
