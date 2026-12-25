import { DATABASE, ENDPOINT, PROJECT } from './appwrite';
import { profilePermissions } from './permissions';
import { readProfile, type Profile } from './profiles';

/** Accounts, the same ones as in the first version, and who is signed in. */

export interface User {
    id: string;
    name: string;
    email: string;
    /** Whether they opened the link that was sent to their email. */
    verified: boolean;
    /** Null while they have not chosen a username, or when it could not be loaded. */
    profile: Profile | null;
    /** Signing up was cut in the middle: there is an account, but nobody can see who it is. */
    needsHandle: boolean;
}

export const PASSWORD_LENGTH = 8;

export type Session = { status: 'checking' | 'out'; user: null } | { status: 'in'; user: User };

/** Says that there may be a session, so visitors without an account never ask for one. */
const HINT = 'shaderhub:signed-in';
/** Where the SDK keeps the session when the browser blocks its cookie. */
const FALLBACK = 'cookieFallback';

const OUT: Session = { status: 'out', user: null };
let session: Session = { status: 'checking', user: null };
const listeners = new Set<() => void>();

function set(next: Session) {
    session = next;
    listeners.forEach((listener) => listener());
}

/** Private modes can refuse to store anything. The session then lasts until the page closes. */
function setHint(on: boolean) {
    try {
        if (on) localStorage.setItem(HINT, '1');
        else {
            localStorage.removeItem(HINT);
            localStorage.removeItem(FALLBACK);
        }
    } catch {
        // Nothing to do about it
    }
}

function hasHint() {
    try {
        return localStorage.getItem(HINT) !== null;
    } catch {
        return false;
    }
}

async function connect() {
    const { Account, Client, ID, Query, TablesDB } = await import('appwrite');
    const client = new Client().setEndpoint(ENDPOINT).setProject(PROJECT);
    return { account: new Account(client), tables: new TablesDB(client), ID, Query };
}

let connection: ReturnType<typeof connect> | null = null;

/** The SDK is only downloaded by who has an account. Its requests carry the session, so they can read what is private. */
function getConnection() {
    connection ??= connect().catch((error: unknown) => {
        connection = null;
        throw error;
    });
    return connection;
}

const getAccount = async () => (await getConnection()).account;

/** The profile of whoever is signed in, complete even when it is private. */
async function ownProfile(id: string): Promise<Profile | null> {
    const { tables, Query } = await getConnection();
    const { rows } = await tables.listRows({ databaseId: DATABASE, tableId: 'users', queries: [Query.equal('user_id', id), Query.limit(1)] });
    return rows.length ? readProfile(rows[0], true) : null;
}

async function loadUser(): Promise<User> {
    const { $id: id, name, email, emailVerification: verified } = await (await getAccount()).get();
    // Without a connection to the profiles, the name of the account is enough
    const profile = await ownProfile(id).catch(() => undefined);
    return { id, name: profile?.name || name, email, verified, profile: profile ?? null, needsHandle: profile === null };
}

async function check() {
    if (!hasHint()) return set(OUT);
    try {
        set({ status: 'in', user: await loadUser() });
    } catch (error) {
        if (errorCode(error) === 401) setHint(false);
        set(OUT);
    }
}

export async function signIn(email: string, password: string): Promise<User> {
    const account = await getAccount();
    try {
        await account.createEmailPasswordSession({ email, password });
    } catch (error) {
        // Already signed in, maybe from another tab
        if (errorType(error) !== 'user_session_already_exists') throw error;
    }
    return enter();
}

/** Shows as signed in whoever has just opened a session, or changed something of their account. */
async function enter(): Promise<User> {
    const user = await loadUser();
    setHint(true);
    set({ status: 'in', user });
    return user;
}

/** The reasons that do not come from Appwrite. */
export class AccountError extends Error {}

const HANDLE_TAKEN = 'That username is taken. Try another one.';

export interface NewAccount {
    handle: string;
    /** Can be empty. */
    name: string;
    email: string;
    password: string;
}

/** Creates an account, its profile, and a session. */
export async function signUp({ handle, name, email, password }: NewAccount): Promise<User> {
    const { account, tables, ID, Query } = await getConnection();
    const { total } = await tables.listRows({ databaseId: DATABASE, tableId: 'users', queries: [Query.equal('user_name', handle), Query.limit(1)] });
    if (total) throw new AccountError(HANDLE_TAKEN);
    await account.create({ userId: ID.unique(), email, password, name: handle });
    try {
        await account.createEmailPasswordSession({ email, password });
    } catch {
        throw new AccountError('Your account is ready, but you could not be signed in. Try to sign in with it.');
    }
    // From here on there is an account: whatever fails can be done later, and does not have to start again
    const { $id } = await account.get();
    await createProfile($id, handle, name).catch(() => {});
    await sendVerification().catch(() => {});
    return enter();
}

async function createProfile(id: string, handle: string, name: string) {
    const { tables } = await getConnection();
    const data = { user_id: id, user_name: handle, public: true, ...(name && { display_name: name }) };
    await tables.createRow({ databaseId: DATABASE, tableId: 'users', rowId: id, data, permissions: profilePermissions(id, true) });
}

/** For an account that has no profile yet. */
export async function chooseHandle(handle: string): Promise<User> {
    const id = session.user?.id;
    if (!id) throw new AccountError('Sign in first.');
    try {
        await createProfile(id, handle, '');
    } catch (error) {
        if (errorCode(error) !== 409) throw error;
        // Private profiles do not show who has a name, but nobody can repeat it. Or another tab was faster
        if (!(await ownProfile(id))) throw new AccountError(HANDLE_TAKEN);
    }
    return enter();
}

/** The pages that the links of the emails open. */
export const VERIFY_PATH = '/verify-email';
export const RESET_PATH = '/reset-password';

/** What the link of an email brings in its address. */
export interface EmailToken {
    userId: string;
    secret: string;
}

export async function sendVerification() {
    await (await getAccount()).createEmailVerification({ url: location.origin + VERIFY_PATH });
}

export async function verifyEmail(token: EmailToken) {
    await (await getAccount()).updateEmailVerification({ ...token });
    // Whoever opens the link can be signed in, or not
    if (hasHint()) await enter().catch(() => {});
}

/** Never says whether there is an account with that email. */
export async function sendRecovery(email: string) {
    try {
        await (await getAccount()).createRecovery({ email, url: location.origin + RESET_PATH });
    } catch (error) {
        if (errorType(error) !== 'user_not_found') throw error;
    }
}

export async function resetPassword(token: EmailToken, password: string) {
    await (await getAccount()).updateRecovery({ ...token, password });
}

export async function changePassword(current: string, next: string) {
    await (await getAccount()).updatePassword({ password: next, oldPassword: current });
}

export async function signOut() {
    try {
        await (await getAccount()).deleteSession({ sessionId: 'current' });
    } catch (error) {
        // A session that is over is as good as closed
        if (errorCode(error) !== 401) throw error;
    }
    setHint(false);
    set(OUT);
}

const field = (error: unknown, key: 'code' | 'type') => (typeof error === 'object' && error !== null && key in error ? (error as Record<string, unknown>)[key] : undefined);
const errorCode = (error: unknown) => field(error, 'code');
const errorType = (error: unknown) => field(error, 'type');

type Task = 'sign-in' | 'sign-up' | 'handle' | 'send' | 'link' | 'password';

/** What went wrong, for whoever was trying. */
export function accountProblem(error: unknown, task: Task): string {
    if (error instanceof AccountError) return error.message;
    const code = errorCode(error);
    const type = errorType(error);
    if (type === 'user_blocked') return 'This account is blocked.';
    if (type === 'user_already_exists' || type === 'user_email_already_exists') return 'There is already an account with that email. Sign in with it, or recover its password.';
    if (type === 'password_recently_used') return 'You have used that password before. Choose a new one.';
    if (type === 'password_personal_data') return 'The password cannot contain your name or your email.';
    if (code === 429) return 'Too many attempts. Wait a few minutes and try again.';
    if (typeof code === 'number' && code >= 500) return 'The server is not answering. Try again in a moment.';
    // Appwrite answers 400 to a password that is too short to be one
    if (task === 'sign-in' && (code === 401 || code === 400)) return 'That email and password do not match any account.';
    if (task === 'password' && code === 401) return 'The current password is not right.';
    if (task === 'link' && (code === 401 || code === 404)) return 'This link has expired, or it was already used.';
    if (code === 400 && task !== 'handle' && task !== 'send') return `Choose a password with at least ${PASSWORD_LENGTH} characters that is not a common one.`;
    if (code === 400) return task === 'send' ? 'That does not look like an email.' : 'That username cannot be used.';
    // Without a code there was no answer
    return typeof code === 'number' && code > 0 ? 'Something went wrong. Try again in a moment.' : 'Could not connect. Check your connection and try again.';
}

let started = false;

export function subscribe(listener: () => void) {
    listeners.add(listener);
    if (!started) {
        started = true;
        void check();
        // Signing in or out in another tab counts for this one
        window.addEventListener('storage', ({ key }) => key === HINT && void check());
    }
    return () => void listeners.delete(listener);
}

export const getSession = () => session;
