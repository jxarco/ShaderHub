import { DATABASE, ENDPOINT, PROJECT } from './appwrite';
import { readProfile, type Profile } from './profiles';

/**
 * Who is signed in, with an account of the first version.
 * It only starts and ends sessions: nothing here changes an account or anything it owns.
 */

export interface User {
    id: string;
    name: string;
    /** Null for an account without a row in the users collection. */
    profile: Profile | null;
}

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
    const { Account, Client, Query, TablesDB } = await import('appwrite');
    const client = new Client().setEndpoint(ENDPOINT).setProject(PROJECT);
    return { account: new Account(client), tables: new TablesDB(client), Query };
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
    const { $id: id, name } = await (await getAccount()).get();
    // Without a connection to the profiles, the name of the account is enough
    const profile = await ownProfile(id).catch(() => null);
    return { id, name: profile?.name || name, profile };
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
    const user = await loadUser();
    setHint(true);
    set({ status: 'in', user });
    return user;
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

/** What went wrong while signing in, for whoever is trying. */
export function signInProblem(error: unknown): string {
    const code = errorCode(error);
    if (errorType(error) === 'user_blocked') return 'This account is blocked.';
    // Appwrite answers 400 to a password that is too short to be one
    if (code === 401 || code === 400) return 'That email and password do not match any account.';
    if (code === 429) return 'Too many attempts. Wait a few minutes and try again.';
    if (typeof code === 'number' && code >= 500) return 'The server is not answering. Try again in a moment.';
    return 'Could not connect. Check your connection and try again.';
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
