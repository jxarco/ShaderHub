import { beforeEach, describe, expect, it, vi } from 'vitest';
import { add, asked, failing, reset, tables, writes } from '../../functions/community/fake-appwrite';

const failure = (code: number, type = '') => Object.assign(new Error(type), { code, type });

/** The accounts of Appwrite, with only what these tests need. Profiles go through the real function. */
const server = vi.hoisted(() => ({ calls: [] as string[], fail: {} as Record<string, unknown> }));

vi.mock('appwrite', async () => {
    const { act } = await import('../../functions/community/actions');
    const { Refusal } = await import('../../functions/community/context');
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
            const rows = [...tables.users.values()].filter((row) => row[column] === value);
            return { rows, total: rows.length };
        };
    }
    class Functions {
        createExecution = async ({ body }: { body: string }) =>
            act(JSON.parse(body), asked('ana-id')).then(
                (value) => ({ responseStatusCode: 200, responseBody: JSON.stringify(value) }),
                (error: unknown) => (error instanceof Refusal ? { responseStatusCode: error.status, responseBody: JSON.stringify({ problem: error.message }) } : { responseStatusCode: 500, responseBody: '{}' })
            );
    }
    return { Client, Account, TablesDB, Storage: class {}, Functions, ID: { unique: () => 'new' }, Query: { equal: (...query: unknown[]) => query, limit: () => [] } };
});

const { accountProblem, changeProfile, chooseHandle, getSession, sendRecovery, signUp } = await import('./account');
const ANA = { handle: 'ana', name: 'Ana', email: 'ana@example.com', password: 'long enough' };

beforeEach(() => {
    Object.assign(server, { calls: [], fail: {} });
    reset();
    vi.stubGlobal('location', { origin: 'https://example.com' });
});

describe('signing up', () => {
    it('creates the account, its profile, and a session', async () => {
        const user = await signUp(ANA);
        expect([server.calls, writes]).toEqual([['create', 'session', 'verification'], ['create users']]);
        expect(tables.users.get('ana-id')).toMatchObject({ user_id: 'ana-id', user_name: 'ana', public: true, display_name: 'Ana' });
        expect(user).toMatchObject({ name: 'Ana', verified: false, needsHandle: false });
        expect(getSession()).toEqual({ status: 'in', user });
    });

    it('does not create anything with a username that is taken', async () => {
        add('users', 'other', { user_id: 'other', user_name: 'ana' });
        await expect(signUp(ANA)).rejects.toThrow(/taken/);
        expect(server.calls).toEqual([]);
    });

    it('asks for a username later when the profile could not be created', async () => {
        failing.add('create users');
        server.fail = { verification: failure(500) };
        expect(await signUp(ANA)).toMatchObject({ profile: null, needsHandle: true });
        failing.clear();
        add('users', 'other', { user_id: 'other', user_name: 'ana' });
        await expect(chooseHandle('ana')).rejects.toThrow(/taken/);
        expect(await chooseHandle('ana2')).toMatchObject({ needsHandle: false, profile: { handle: 'ana2' } });
    });
});

it('shows the changes of a profile in the session', async () => {
    await signUp(ANA);
    await changeProfile({ name: 'Ana CG', bio: 'Noise', avatar: { kind: 'github', name: 'ana' }, isPublic: false });
    expect(getSession().user).toMatchObject({ name: 'Ana CG', profile: { handle: 'ana', bio: 'Noise', avatar: 'https://avatars.githubusercontent.com/ana?s=200', isPublic: false } });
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
