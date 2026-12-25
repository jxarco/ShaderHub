import { createInterface } from 'node:readline';
import { ENDPOINT, PROJECT } from '../src/data/appwrite.ts';

/** What the scripts that change something in Appwrite share. The API key is asked for every time, and never shown or saved. */

let key = '';

export async function askKey(question: string) {
    key = await ask(question, true);
}
export const hasKey = () => key !== '';

export class Refused extends Error {
    status: number;
    constructor(status: number, message: string) {
        super(message);
        this.status = status;
    }
}

/** `anonymous` asks without the key, as anyone could. */
export async function request<T>(method: string, path: string, { queries = [], body, anonymous = false }: { queries?: object[]; body?: object; anonymous?: boolean } = {}): Promise<T> {
    const search = new URLSearchParams(queries.map((query, i) => [`queries[${i}]`, JSON.stringify(query)]));
    const form = body instanceof FormData;
    const response = await fetch(`${ENDPOINT}${path}${queries.length ? `?${search}` : ''}`, {
        method,
        headers: { 'X-Appwrite-Project': PROJECT, ...(key && !anonymous && { 'X-Appwrite-Key': key }), ...(body && !form && { 'Content-Type': 'application/json' }) },
        body: form ? body : body && JSON.stringify(body)
    });
    const answer = (await response.json().catch(() => ({}))) as { message?: string };
    if (!response.ok) throw new Refused(response.status, `${method} ${path}: ${answer.message ?? response.status}`);
    return answer as T;
}

/** Asks for something in the terminal. Secrets are not shown while they are written. */
export function ask(question: string, secret = false): Promise<string> {
    if (!process.stdin.isTTY) return Promise.resolve('');
    return new Promise((resolve) => {
        const terminal = createInterface({ input: process.stdin, output: process.stdout, terminal: true, historySize: 0 });
        if (secret) {
            process.stdout.write(question);
            Object.assign(terminal, { _writeToOutput: () => {} });
        }
        terminal.question(secret ? '' : question, (answer) => {
            terminal.close();
            if (secret) console.log();
            resolve(answer.trim());
        });
    });
}
