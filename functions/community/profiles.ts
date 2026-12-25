import { avatarAddress, BIO_LENGTH, HANDLE_TAKEN, handleProblem, NAME_LENGTH, type AvatarChoice } from '../../src/data/profiles.ts';
import { profilePermissions } from '../../src/data/permissions.ts';
import { findShader, Refusal, signedIn, text, type Context } from './context.ts';
import { equal, Failure, limit, type Row } from './database.ts';

/** Who has an account, as the others see them. */

type Asked = Record<string, unknown>;

export interface SavedProfile {
    row: Row;
}

const findProfile = async ({ db }: Context, userId: string): Promise<Row | null> => (await db.list('users', [equal('user_id', userId), limit(1)])).rows[0] ?? null;

/** The last step of creating an account. Asking again gives the profile that there is. */
export async function createProfile(context: Context, { handle, name }: Asked): Promise<SavedProfile> {
    const { db } = context;
    const userId = signedIn(context);
    const wanted = text(handle).trim();
    const problem = handleProblem(wanted);
    if (problem) throw new Refusal(400, problem);
    const existing = await findProfile(context, userId);
    if (existing) return { row: existing };
    const { total } = await db.list('users', [equal('user_name', wanted), limit(1)]);
    if (total) throw new Refusal(409, HANDLE_TAKEN);
    const displayName = text(name).trim().slice(0, NAME_LENGTH);
    // Two at once with the same name: there can only be one, and the other gets nothing
    const row = await db.create('users', userId, { user_id: userId, user_name: wanted, public: true, ...(displayName && { display_name: displayName }) }, profilePermissions(userId, true));
    if (!row) throw new Refusal(409, HANDLE_TAKEN);
    return { row };
}

/** Pictures are never uploaded: they are the one of a shader, or the one that someone has on GitHub. */
async function readAvatar(context: Context, value: unknown): Promise<string | null> {
    if (value === null) return null;
    const choice = value as AvatarChoice;
    if (choice.kind === 'shader') {
        const shader = await findShader(context, choice.shaderId);
        if (shader.author !== context.userId || !shader.isPublic) throw new Refusal(400, 'Your picture can only be the one of a public shader of yours.');
    }
    const address = avatarAddress(choice);
    if (!address) throw new Refusal(400, 'That is not a GitHub username.');
    return address;
}

/** Without an avatar, it keeps the one there is. */
export async function changeProfile(context: Context, { name, bio, avatar, isPublic }: Asked): Promise<SavedProfile> {
    const userId = signedIn(context);
    const profile = await findProfile(context, userId);
    if (!profile) throw new Refusal(403, 'Choose your username first.');
    const about = text(bio).trim();
    if (about.length > BIO_LENGTH) throw new Refusal(400, `What you tell about yourself has up to ${BIO_LENGTH} characters.`);
    const data = {
        display_name: text(name).trim().slice(0, NAME_LENGTH) || null,
        description: about || null,
        public: isPublic === true,
        ...(avatar !== undefined && { avatar: await readAvatar(context, avatar) })
    };
    const row = await context.db.update('users', profile.$id, data, profilePermissions(userId, isPublic === true)).catch((error: unknown) => {
        if (error instanceof Failure && error.status === 400) throw new Refusal(400, 'Something in it is too long to be saved.');
        throw error;
    });
    return { row };
}
