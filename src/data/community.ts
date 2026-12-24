import type { Language, Project } from '@/format/project';
import { readV1, type V1Asset } from '@/format/v1';
import { readThreads, type Thread } from './comments';
import { readProfile, type Profile } from './profiles';

/**
 * The shaders of the community, stored in Appwrite by the first version of ShaderHub.
 * Everything here only reads: plain GET requests, without the session of whoever is signed in.
 */

export const ENDPOINT = 'https://cloud.appwrite.io/v1';
export const PROJECT = '68b709f30027f98a667b';
const DATABASE = '68b70c8f002d2fe08d90';
const BUCKET = '68b70c6b0004ae91e454';

const PAGE = 100;
const PICTURE_PREFIX = '_preview_';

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
    /** The picture its author saved with it. */
    picture: string | null;
    /** The file with its code. */
    fileId: string;
}

interface Query {
    method: string;
    attribute?: string;
    values?: unknown[];
}

type Row = Record<string, unknown>;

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

/** Asks once per visit. A failed attempt can be repeated. */
function once<T>(load: () => Promise<T>): () => Promise<T> {
    let result: Promise<T> | null = null;
    return () => {
        result ??= load().catch((error: unknown) => {
            result = null;
            throw error;
        });
        return result;
    };
}

const PROFILE_FIELDS: Query = { method: 'select', values: ['user_id', 'user_name', 'display_name', 'description', 'avatar', 'public'] };

export const listProfiles = once(async () => {
    const rows = await getAll(documents('users'), 'documents', [PROFILE_FIELDS]);
    return rows.map((row) => readProfile(row));
});

/** The profile of whoever is signed in, complete even when it is private. */
export async function ownProfile(userId: string): Promise<Profile | null> {
    const [row] = await getAll(documents('users'), 'documents', [PROFILE_FIELDS, { method: 'equal', attribute: 'user_id', values: [userId] }]);
    return row ? readProfile(row, true) : null;
}

export const listCommunityShaders = once(async (): Promise<CommunityShader[]> => {
    const [rows, files, profiles] = await Promise.all([
        getAll(documents('shaders'), 'documents', [PUBLIC]),
        getAll(`/storage/buckets/${BUCKET}/files`, 'files', [{ method: 'startsWith', attribute: 'name', values: [PICTURE_PREFIX] }]),
        listProfiles()
    ]);
    const pictures = new Map(files.map((file) => [text(file.name), text(file.$id)]));
    const authors = new Map(profiles.map((profile) => [profile.id, profile]));
    return rows.map((row) => {
        const id = text(row.$id);
        const picture = pictures.get(`${PICTURE_PREFIX}${id}.png`);
        const authorId = text(row.author_id);
        const author = authors.get(authorId);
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
            picture: picture ? fileUrl(picture) : null,
            fileId: text(row.file_id)
        };
    });
});

/** What people say about a shader. Asked again every time, because it is a conversation. */
export async function listComments(shaderId: string): Promise<Thread[]> {
    const [rows, profiles] = await Promise.all([
        getAll(documents('interactions'), 'documents', [
            { method: 'equal', attribute: 'shader_id', values: [shaderId] },
            { method: 'equal', attribute: 'type', values: ['comment', 'comment-reply'] }
        ]),
        listProfiles()
    ]);
    return readThreads(rows, profiles);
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
}

/** Null when there is no public shader with this id. */
export async function openCommunityShader(id: string): Promise<OpenedShader | null> {
    const shader = (await listCommunityShaders()).find((shader) => shader.id === id);
    if (!shader) return null;
    const [response, assets] = await Promise.all([fetch(fileDataUrl(shader.fileId)), listAssets()]);
    if (!response.ok) throw new Error(`Appwrite answered ${response.status}`);
    const project = readV1(await response.json(), shader, assets);
    return project && { shader, project };
}
