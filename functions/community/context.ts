import { randomUUID } from 'node:crypto';
import { after, equal, limit, type Database, type Files, type Row, type Table } from './database.ts';

/** What every action can use. */
export interface Context {
    db: Database;
    files: Files;
    /** Empty for someone without a session. */
    userId: string;
    account: () => Promise<{ name: string; verified: boolean }>;
    now: number;
}

/** Why something cannot be done, to show to whoever tried. */
export class Refusal extends Error {
    status: number;
    constructor(status: number, problem: string) {
        super(problem);
        this.status = status;
    }
}

/** How many rows to ask for at once. */
export const PAGE = 100;

export const newId = () => randomUUID().replaceAll('-', '');
export const text = (value: unknown) => (typeof value === 'string' ? value : '');

export function signedIn({ userId }: Context): string {
    if (!userId) throw new Refusal(401, 'Your session is over. Sign out, and sign in again.');
    return userId;
}

/** Private shaders do not exist for anyone but their author. */
export async function findShader({ db, userId }: Context, id: unknown) {
    const row = text(id) ? await db.get('shaders', text(id)) : null;
    const author = text(row?.author_id);
    // Null means public: the first shaders were saved before there was a choice
    const isPublic = row?.public !== false;
    if (!row || !(isPublic || (userId && author === userId))) throw new Refusal(404, 'This shader is not here any more.');
    return { id: row.$id, author, isPublic, row };
}

export async function checkEmail(context: Context, what: string) {
    if (!(await context.account()).verified) throw new Refusal(403, `Confirm your email before showing ${what} to everyone. You can ask for a new link in your account, and save it as private until then.`);
}

/** How many rows someone has added in the last `time`. */
export async function countSince({ db, userId, now }: Context, table: Table, types: string[], time: number): Promise<number> {
    const recent = [equal('author_id', userId), after(now - time), limit(1)];
    const totals = await Promise.all(types.length ? types.map((type) => db.list(table, [equal('type', type), ...recent])) : [db.list(table, recent)]);
    return totals.reduce((sum, { total }) => sum + total, 0);
}

export async function removeAll(db: Database, find: () => Promise<{ rows: Row[] }>) {
    for (let { rows } = await find(); rows.length; { rows } = await find()) await Promise.all(rows.map(({ $id }) => db.remove('interactions', $id)));
}
