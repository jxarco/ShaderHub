import { ENDPOINT, PROJECT } from './appwrite';

async function connect() {
    const { Account, Client, Functions, ID, Query, Storage, TablesDB } = await import('appwrite');
    const client = new Client().setEndpoint(ENDPOINT).setProject(PROJECT);
    return { client, account: new Account(client), tables: new TablesDB(client), storage: new Storage(client), functions: new Functions(client), ID, Query };
}

let connection: ReturnType<typeof connect> | null = null;

/** The SDK is only downloaded by who has an account. Its requests carry the session, so they can read what is private. */
export function getConnection() {
    connection ??= connect().catch((error: unknown) => {
        connection = null;
        throw error;
    });
    return connection;
}
