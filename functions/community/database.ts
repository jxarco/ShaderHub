import { BUCKET, DATABASE } from '../../src/data/appwrite.ts';

/** What the function needs from the tables and the storage. */

export type Row = Record<string, unknown> & { $id: string; $createdAt: string; $permissions: string[] };
export type Table = 'shaders' | 'users' | 'interactions' | 'collections';

export interface Condition {
    method: 'equal' | 'greaterThan' | 'limit' | 'offset';
    attribute?: string;
    values: unknown[];
}

export const equal = (attribute: string, value: string): Condition => ({ method: 'equal', attribute, values: [value] });
export const after = (time: number): Condition => ({ method: 'greaterThan', attribute: '$createdAt', values: [new Date(time).toISOString()] });
export const limit = (rows: number): Condition => ({ method: 'limit', values: [rows] });
export const offset = (rows: number): Condition => ({ method: 'offset', values: [rows] });

export interface Database {
    list(table: Table, conditions: Condition[]): Promise<{ rows: Row[]; total: number }>;
    /** Null when there is no such row. */
    get(table: Table, id: string): Promise<Row | null>;
    /** Null when there is already one with that id. */
    create(table: Table, id: string, data: Record<string, unknown>, permissions: string[]): Promise<Row | null>;
    /** Without permissions, it keeps the ones it has. */
    update(table: Table, id: string, data: Record<string, unknown>, permissions?: string[]): Promise<Row>;
    /** A row that is not there counts as deleted. */
    remove(table: Table, id: string): Promise<void>;
    increment(table: Table, id: string, column: string): Promise<void>;
}

/** A file of the storage. */
export interface Stored {
    $id: string;
    name: string;
    $permissions: string[];
}

export interface Files {
    named(name: string): Promise<Stored[]>;
    create(id: string, file: File, permissions: string[]): Promise<Stored>;
    setPermissions(id: string, permissions: string[]): Promise<Stored>;
    /** A file that is not there counts as deleted. */
    remove(id: string): Promise<void>;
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
        const form = body instanceof FormData;
        const response = await fetch(`${endpoint}${path}${conditions.length ? `?${search}` : ''}`, {
            method,
            headers: { ...headers, ...(body && !form && { 'Content-Type': 'application/json' }) },
            body: form ? body : body && JSON.stringify(body)
        });
        const answer = response.status === 204 ? null : await response.json().catch(() => null);
        if (!response.ok) throw new Failure(response.status, `${method} ${path}: ${answer?.message ?? response.status}`);
        return answer as T;
    };
}

/** What to answer instead of failing with this status. */
const unless = <T>(status: number, value: T) => (error: unknown) => {
    if (error instanceof Failure && error.status === status) return value;
    throw error;
};

export function openDatabase(request: Request): Database {
    const rows = (table: Table) => `/tablesdb/${DATABASE}/tables/${table}/rows`;
    const row = (table: Table, id: string) => `${rows(table)}/${encodeURIComponent(id)}`;
    return {
        list: (table, conditions) => request('GET', rows(table), { conditions }),
        get: (table, id) => request<Row>('GET', row(table, id)).catch(unless(404, null)),
        create: (table, rowId, data, permissions) => request<Row>('POST', rows(table), { body: { rowId, data, permissions } }).catch(unless(409, null)),
        update: (table, id, data, permissions) => request('PATCH', row(table, id), { body: { data, ...(permissions && { permissions }) } }),
        remove: async (table, id) => void (await request('DELETE', row(table, id)).catch(unless(404, null))),
        increment: async (table, id, column) => void (await request('PATCH', `${row(table, id)}/${column}/increment`, { body: { value: 1 } }))
    };
}

export function openFiles(request: Request): Files {
    const files = `/storage/buckets/${BUCKET}/files`;
    const one = (id: string) => `${files}/${encodeURIComponent(id)}`;
    return {
        named: async (name) => (await request<{ files: Stored[] }>('GET', files, { conditions: [equal('name', name), limit(100)] })).files,
        create: (id, file, permissions) => {
            const body = new FormData();
            body.set('fileId', id);
            body.set('file', file);
            for (const permission of permissions) body.append('permissions[]', permission);
            return request('POST', files, { body });
        },
        setPermissions: (id, permissions) => request('PUT', one(id), { body: { permissions } }),
        remove: async (id) => void (await request('DELETE', one(id)).catch(unless(404, null)))
    };
}
