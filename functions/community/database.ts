import { DATABASE } from '../../src/data/appwrite.ts';

/** What the function needs from the tables. */

export type Row = Record<string, unknown> & { $id: string; $createdAt: string };
export type Table = 'shaders' | 'users' | 'interactions';

export interface Condition {
    method: 'equal' | 'greaterThan' | 'limit';
    attribute?: string;
    values: unknown[];
}

export const equal = (attribute: string, value: string): Condition => ({ method: 'equal', attribute, values: [value] });
export const after = (time: number): Condition => ({ method: 'greaterThan', attribute: '$createdAt', values: [new Date(time).toISOString()] });
export const limit = (rows: number): Condition => ({ method: 'limit', values: [rows] });

export interface Database {
    list(table: Table, conditions: Condition[]): Promise<{ rows: Row[]; total: number }>;
    /** Null when there is no such row. */
    get(table: Table, id: string): Promise<Row | null>;
    /** False when there is already one with that id. */
    create(table: Table, id: string, data: Record<string, unknown>, permissions: string[]): Promise<boolean>;
    update(table: Table, id: string, data: Record<string, unknown>): Promise<void>;
    /** A row that is not there counts as deleted. */
    remove(table: Table, id: string): Promise<void>;
    increment(table: Table, id: string, column: string): Promise<void>;
}

/** An answer from Appwrite that is not the one expected. */
export class Failure extends Error {
    status: number;
    constructor(status: number, message: string) {
        super(message);
        this.status = status;
    }
}

export type Request = <T>(method: string, path: string, options?: { conditions?: Condition[]; body?: object }) => Promise<T>;

/** `headers` say who is asking. */
export function createRequest(endpoint: string, headers: Record<string, string>): Request {
    return async <T>(method: string, path: string, { conditions = [], body }: { conditions?: Condition[]; body?: object } = {}) => {
        const search = new URLSearchParams(conditions.map((condition, i) => [`queries[${i}]`, JSON.stringify(condition)]));
        const response = await fetch(`${endpoint}${path}${conditions.length ? `?${search}` : ''}`, {
            method,
            headers: { ...headers, ...(body && { 'Content-Type': 'application/json' }) },
            body: body && JSON.stringify(body)
        });
        const answer = response.status === 204 ? null : await response.json().catch(() => null);
        if (!response.ok) throw new Failure(response.status, `${method} ${path}: ${answer?.message ?? response.status}`);
        return answer as T;
    };
}

export function openDatabase(request: Request): Database {
    const rows = (table: Table) => `/tablesdb/${DATABASE}/tables/${table}/rows`;
    const row = (table: Table, id: string) => `${rows(table)}/${encodeURIComponent(id)}`;
    /** What to answer instead of failing with this status. */
    const unless = <T>(status: number, value: T) => (error: unknown) => {
        if (error instanceof Failure && error.status === status) return value;
        throw error;
    };
    return {
        list: (table, conditions) => request('GET', rows(table), { conditions }),
        get: (table, id) => request<Row>('GET', row(table, id)).catch(unless(404, null)),
        create: (table, rowId, data, permissions) => request('POST', rows(table), { body: { rowId, data, permissions } }).then(() => true).catch(unless(409, false)),
        update: async (table, id, data) => void (await request('PATCH', row(table, id), { body: { data } })),
        remove: async (table, id) => void (await request('DELETE', row(table, id)).catch(unless(404, null))),
        increment: async (table, id, column) => void (await request('PATCH', `${row(table, id)}/${column}/increment`, { body: { value: 1 } }))
    };
}
