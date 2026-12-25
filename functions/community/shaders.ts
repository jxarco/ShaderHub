import { pictureName } from '../../src/data/appwrite.ts';
import { cleanDetails, cleanName, MAX_CODE, MAX_PICTURE, type Details } from '../../src/data/details.ts';
import { interactionPermissions, shaderPermissions } from '../../src/data/permissions.ts';
import { parseProject, type Project } from '../../src/format/project.ts';
import { countSince, findShader, newId, PAGE, Refusal, removeAll, signedIn, text, type Context } from './context.ts';
import { equal, Failure, limit, offset, type Row, type Stored } from './database.ts';

/**
 * The shaders of each account. One is a row with what is told about it, a file with its code, and a picture.
 * Nobody can put anything else in the storage: the code has to be a project, and the picture a PNG.
 */

/** What is in the account after saving something. */
export interface Saved {
    row: Row;
    picture: Stored | null;
}

type Asked = Record<string, unknown>;

export const SHADER_LIMITS = { recent: { most: 10, time: 60 * 60_000 }, total: 200 };

function readProject(code: unknown): Project {
    // Every character takes at least a byte: something enormous is not even read
    if (text(code).length > MAX_CODE) throw tooBig();
    let project: Project | null = null;
    try {
        project = parseProject(JSON.parse(text(code)));
    } catch {
        // Not a project
    }
    if (!project) throw new Refusal(400, 'That is not a shader.');
    return project;
}

const tooBig = () => new Refusal(400, `The most that can be saved is ${MAX_CODE / 1024} KB.`);

function codeFile({ base: _, updatedAt: __, ...project }: Project, id: string, name: string): File {
    const file = new File([JSON.stringify({ ...project, id, name })], 'shader.json', { type: 'application/json' });
    if (file.size > MAX_CODE) throw tooBig();
    return file;
}

const PNG = Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);

/** Without a good picture, a shader is still a shader. */
function pictureFile(id: string, picture: unknown): File | null {
    if (!text(picture) || text(picture).length > (MAX_PICTURE * 4) / 3 + 4) return null;
    const data = Buffer.from(text(picture), 'base64');
    return data.length <= MAX_PICTURE && data.subarray(0, PNG.length).equals(PNG) ? new File([data], pictureName(id), { type: 'image/png' }) : null;
}

/** Puts a new picture in the place of the old one, or gives the one there is. */
async function savePicture({ files }: Context, id: string, picture: unknown, permissions: string[]): Promise<Stored | null> {
    const file = pictureFile(id, picture);
    try {
        const before = await files.named(pictureName(id));
        if (!file) return before[0] ?? null;
        const saved = await files.create(newId(), file, permissions);
        await Promise.allSettled(before.map(({ $id }) => files.remove($id)));
        return saved;
    } catch {
        // The next time it is saved
        return null;
    }
}

const backend = ({ language }: Project) => (language === 'glsl' ? 'webgl' : 'webgpu');
const columns = ({ name, description, tags, isPublic, remixable }: Details) => ({ name, description, tags, public: isPublic, remixable });

/** Appwrite answers 400 when a text does not fit in its column. */
function explainSize(error: unknown): never {
    if (error instanceof Failure && error.status === 400) throw new Refusal(400, 'Something in it is too long to be saved.');
    throw error;
}

async function findOwn(context: Context, id: unknown) {
    const userId = signedIn(context);
    const shader = await findShader(context, id);
    if (shader.author !== userId) throw new Refusal(403, 'Only its author can change a shader.');
    return shader;
}

async function checkEmail(context: Context) {
    if (!(await context.account()).verified) throw new Refusal(403, 'Confirm your email before showing a shader to everyone. You can ask for a new link in your account, and save it as private until then.');
}

export async function createShader(context: Context, { code, picture, details }: Asked): Promise<Saved> {
    const { db, files } = context;
    const userId = signedIn(context);
    const project = readProject(code);
    const told = cleanDetails(details);
    const [recent, { total }, account, profile, original] = await Promise.all([
        countSince(context, 'shaders', [], SHADER_LIMITS.recent.time),
        db.list('shaders', [equal('author_id', userId), limit(1)]),
        context.account(),
        db.list('users', [equal('user_id', userId), limit(1)]),
        project.origin ? db.get('shaders', project.origin.id) : null
    ]);
    if (total >= SHADER_LIMITS.total) throw new Refusal(403, `An account has up to ${SHADER_LIMITS.total} shaders. Delete one to save this.`);
    if (recent >= SHADER_LIMITS.recent.most) throw new Refusal(429, 'That is a lot of new shaders in a short time. Try again in an hour.');
    if (told.isPublic) await checkEmail(context);
    if (original?.remixable === false && original.author_id !== userId) throw new Refusal(403, 'Its author does not let others save copies of it.');

    const id = newId();
    const permissions = shaderPermissions(userId, told.isPublic);
    const { $id: fileId } = await files.create(newId(), codeFile(project, id, told.name), permissions);
    const data = {
        ...columns(told),
        author_id: userId,
        author_name: text(profile.rows[0]?.display_name) || account.name,
        file_id: fileId,
        like_count: 0,
        view_count: 0,
        backend: backend(project),
        ...(original && { original_id: original.$id })
    };
    const row = await db.create('shaders', id, data, permissions).catch(async (error: unknown) => {
        await files.remove(fileId).catch(() => {});
        return explainSize(error);
    });
    if (!row) throw new Error('There was already a shader with a new id');
    return { row, picture: await savePicture(context, id, picture, permissions) };
}

/** The status of an answer that means that there is a newer version. */
export const CONFLICT = 409;

/** Saves new code. The old one is deleted at the end, so nothing is lost halfway. */
export async function updateShader(context: Context, { shaderId, base, overwrite, code, picture }: Asked): Promise<Saved> {
    const { db, files } = context;
    const { id, author, isPublic, row: before } = await findOwn(context, shaderId);
    const project = readProject(code);
    if (before.file_id !== base && overwrite !== true) throw new Refusal(CONFLICT, 'It changed somewhere else.');
    const permissions = shaderPermissions(author, isPublic);
    const name = cleanName(project.name);
    const { $id: fileId } = await files.create(newId(), codeFile(project, id, name), permissions);
    const row = await db.update('shaders', id, { file_id: fileId, name, backend: backend(project) }).catch(async (error: unknown) => {
        await files.remove(fileId).catch(() => {});
        return explainSize(error);
    });
    // What is left over does not change what anyone sees
    if (text(before.file_id)) await files.remove(text(before.file_id)).catch(() => {});
    return { row, picture: await savePicture(context, id, picture, permissions) };
}

/** Changes what is told about a shader, and who can see it, with everything that others said about it. */
export async function changeDetails(context: Context, { shaderId, details }: Asked): Promise<Saved> {
    const { db, files } = context;
    const { id, author, isPublic: wasPublic, row: before } = await findOwn(context, shaderId);
    const told = cleanDetails(details, { description: text(before.description), tags: Array.isArray(before.tags) ? before.tags : [] });
    if (told.isPublic && !wasPublic) await checkEmail(context);
    const permissions = shaderPermissions(author, told.isPublic);
    const pictures = await files.named(pictureName(id));
    const updateRow = () => db.update('shaders', id, columns(told), permissions).catch(explainSize);
    // Done every time, so when it stops halfway it is enough to try again
    const updateRest = async () => {
        await Promise.all([text(before.file_id), ...pictures.map(({ $id }) => $id)].filter(Boolean).map((file) => files.setPermissions(file, permissions)));
        await showInteractions(context, { id, author, isPublic: told.isPublic });
    };
    // Something public always has its code, and something private is never listed
    if (told.isPublic) await updateRest();
    const row = await updateRow();
    if (!told.isPublic) await updateRest();
    return { row, picture: pictures[0] ? { ...pictures[0], $permissions: permissions } : null };
}

/** Likes and comments are seen by whoever can see the shader. */
async function showInteractions({ db }: Context, shader: { id: string; author: string; isPublic: boolean }) {
    for (let seen = 0; ; ) {
        const { rows, total } = await db.list('interactions', [equal('shader_id', shader.id), limit(PAGE), offset(seen)]);
        const wrong = rows.map((row) => ({ row, permissions: interactionPermissions(text(row.author_id), shader) })).filter(({ row, permissions }) => [...row.$permissions].sort().join() !== [...permissions].sort().join());
        await Promise.all(wrong.map(({ row, permissions }) => db.update('interactions', row.$id, {}, permissions)));
        seen += rows.length;
        if (!rows.length || seen >= total) return;
    }
}

/** For good, with what others said about it. The row goes last: while it is there, this can be tried again. */
export async function deleteShader(context: Context, shaderId: unknown): Promise<object> {
    const { db, files } = context;
    const { id, row } = await findOwn(context, shaderId);
    const pictures = await files.named(pictureName(id));
    await removeAll(db, () => db.list('interactions', [equal('shader_id', id), limit(PAGE)]));
    await Promise.all([text(row.file_id), ...pictures.map(({ $id }) => $id)].filter(Boolean).map((file) => files.remove(file)));
    await db.remove('shaders', id);
    return {};
}
