import { expect } from 'vitest';
import type { Context } from './context';
import { Failure, type Condition, type Database, type Files, type Row, type Stored, type Table } from './database';

/** For the tests: tables and files that only last until the next `reset`. */

export const NOW = Date.parse('2026-12-25T12:00:00Z');
export const at = (minutes: number) => new Date(NOW + minutes * 60_000).toISOString();

export const tables: Record<Table, Map<string, Row>> = { shaders: new Map(), users: new Map(), interactions: new Map(), collections: new Map() };
export const stored = new Map<string, Stored & { file: File }>();
/** What was changed, in order. */
export const writes: string[] = [];
/** The writes that do not work. */
export const failing = new Set<string>();

export function reset() {
    for (const map of [...Object.values(tables), stored, failing]) map.clear();
    writes.length = 0;
}

function write(what: string) {
    if (failing.has(what)) throw new Failure(500, what);
    writes.push(what);
}

/** Something that was already there, from the first version. */
export const add = (table: Table, id: string, data: object) => void tables[table].set(id, { $id: id, $createdAt: at(-600), $permissions: [], ...data });

const matches = (row: Row, { method, attribute = '', values }: Condition) => (method === 'equal' ? values.includes(row[attribute]) : method === 'greaterThan' ? String(row[attribute]) > String(values[0]) : true);
const existing = <T>(item: T | undefined): T => {
    if (!item) throw new Failure(404, 'Not found');
    return item;
};

const db: Database = {
    list: async (table, conditions) => {
        const rows = [...tables[table].values()].filter((row) => conditions.every((condition) => matches(row, condition)));
        const value = (method: Condition['method'], otherwise: number) => Number(conditions.find((condition) => condition.method === method)?.values[0] ?? otherwise);
        return { rows: rows.slice(value('offset', 0)).slice(0, value('limit', 25)), total: rows.length };
    },
    get: async (table, id) => (tables[table].has(id) ? { ...tables[table].get(id)! } : null),
    create: async (table, id, data, permissions) => {
        if (tables[table].has(id)) return null;
        if (Object.values(data).some((value) => String(value).length > 5000)) throw new Failure(400, 'Too long');
        write(`create ${table}`);
        const row = { $id: id, $createdAt: at(0), $permissions: permissions, ...data };
        tables[table].set(id, row);
        return { ...row };
    },
    update: async (table, id, data, permissions) => {
        write(`update ${table}`);
        return { ...Object.assign(existing(tables[table].get(id)), data, permissions && { $permissions: permissions }) };
    },
    remove: async (table, id) => {
        write(`remove ${table}`);
        tables[table].delete(id);
    },
    increment: async (table, id, column) => {
        const row = existing(tables[table].get(id));
        row[column] = Number(row[column] ?? 0) + 1;
    }
};

const files: Files = {
    named: async (name) => [...stored.values()].filter((file) => file.name === name),
    create: async (id, file, permissions) => {
        write(`upload ${file.type}`);
        const item = { $id: id, name: file.name, $permissions: permissions, file };
        stored.set(id, item);
        return item;
    },
    setPermissions: async (id, permissions) => {
        write('update file');
        return Object.assign(existing(stored.get(id)), { $permissions: permissions });
    },
    remove: async (id) => {
        write('remove file');
        stored.delete(id);
    }
};

export const asked = (userId: string, { verified = true, now = NOW } = {}): Context => ({ db, files, userId, account: async () => ({ name: `${userId} account`, verified }), now });

export const refused = (status: number, problem: RegExp | string = '') => ({ status, message: expect.stringMatching(problem) });
