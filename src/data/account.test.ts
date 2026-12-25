import { beforeEach, describe, expect, it, vi } from 'vitest';

const failure = (code: number, type = '') => Object.assign(new Error(type), { code, type });

/** Appwrite, with only what these tests need. */
const server = vi.hoisted(() => ({
    calls: [] as string[],
    rows: [] as Record<string, unknown>[],
    permissions: [] as string[],
    fail: {} as Record<string, unknown>
}));

vi.mock('appwrite', () => {
    const call = (name: string) => {
        server.calls.push(name);
        if (server.fail[name]) throw server.fail[name];
    };
    class Client {
        setEndpoint = () => this;
        setProject = () => this;
    }
    class Account {
        get = async () => ({ $id: 'ana-id', name: 'ana', email: 'ana@example.com', emailVerification: false });
        create = async () => call('create');
        createEmailPasswordSession = async () => call('session');
        createEmailVerification = async () => call('verification');
        createRecovery = async () => call('recovery');
    }
    class TablesDB {
        listRows = async ({ queries: [[column, value]] }: { queries: [string, string][] }) => {
            const rows = server.rows.filter((row) => row[column] === value);
            return { rows, total: rows.length };
        };
        createRow = async ({ data, permissions }: { data: Record<string, unknown>; permissions: string[] }) => {
            call('profile');
            server.rows.push(data);
            server.permissions = permissions;
        };
    }
    return { Client, Account, TablesDB, Storage: class {}, Functions: class {}, ID: { unique: () => 'new' }, Query: { equal: (...query: unknown[]) => query, limit: () => [] } };
});

const { accountProblem, chooseHandle, getSession, sendRecovery, signUp } = await import('./account');
const ANA = { handle: 'ana', name: 'Ana', email: 'ana@example.com', password: 'long enough' };

beforeEach(() => {
    Object.assign(server, { calls: [], rows: [], permissions: [], fail: {} });
    vi.stubGlobal('location', { origin: 'https://example.com' });
});

describe('signing up', () => {
    it('creates the account, a profile that only its owner changes, and a session', async () => {
        const user = await signUp(ANA);
        expect(server.calls).toEqual(['create', 'session', 'profile', 'verification']);
        expect(server.rows).toEqual([{ user_id: 'ana-id', user_name: 'ana', public: true, display_name: 'Ana' }]);
        expect(server.permissions).toEqual(['read("any")', 'update("user:ana-id")']);
        expect(user).toMatchObject({ name: 'Ana', verified: false, needsHandle: false });
        expect(getSession()).toEqual({ status: 'in', user });
    });

    it('does not create anything with a username that is taken', async () => {
        server.rows = [{ user_id: 'other', user_name: 'ana' }];
        await expect(signUp(ANA)).rejects.toThrow(/taken/);
        expect(server.calls).toEqual([]);
    });

    it('asks for a username later when the profile could not be created', async () => {
        server.fail = { profile: failure(409), verification: failure(500) };
        expect(await signUp(ANA)).toMatchObject({ profile: null, needsHandle: true });
        await expect(chooseHandle('ana')).rejects.toThrow(/taken/);
        server.fail = {};
        expect(await chooseHandle('ana2')).toMatchObject({ needsHandle: false, profile: { handle: 'ana2' } });
    });
});

it('does not tell whether an email has an account', async () => {
    server.fail = { recovery: failure(404, 'user_not_found') };
    await expect(sendRecovery('nobody@example.com')).resolves.toBeUndefined();
    server.fail = { recovery: failure(429) };
    await expect(sendRecovery('nobody@example.com')).rejects.toMatchObject({ code: 429 });
});

it('explains what went wrong', () => {
    expect(accountProblem({ code: 401, type: 'user_invalid_credentials' }, 'sign-in')).toMatch(/do not match/);
    expect(accountProblem({ code: 401, type: 'user_blocked' }, 'sign-in')).toMatch(/blocked/);
    expect(accountProblem({ code: 429 }, 'sign-in')).toMatch(/Too many/);
    expect(accountProblem({ code: 503 }, 'sign-up')).toMatch(/server/);
    expect(accountProblem(new TypeError('Failed to fetch'), 'sign-in')).toMatch(/connection/);
    expect(accountProblem({ code: 0 }, 'sign-in')).toMatch(/connection/);
    expect(accountProblem({ code: 409, type: 'user_already_exists' }, 'sign-up')).toMatch(/already an account/);
    expect(accountProblem({ code: 400, type: 'general_argument_invalid' }, 'sign-up')).toMatch(/at least 8/);
    expect(accountProblem({ code: 401, type: 'user_invalid_credentials' }, 'password')).toMatch(/current password/);
    expect(accountProblem({ code: 401, type: 'user_invalid_token' }, 'link')).toMatch(/expired/);
    expect(accountProblem({ code: 403 }, 'send')).toMatch(/went wrong/);
});
