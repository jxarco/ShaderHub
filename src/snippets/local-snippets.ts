import { useSyncExternalStore } from 'react';
import { createId, LANGUAGES, type Language } from '@/format/project';
import { catalog } from './catalog';
import { collect, namesIn, readDefinitions, type Definition, type Library } from './definitions';

/** Snippets that someone saved in this browser. Nothing here talks to a server. */

export interface LocalSnippet {
    id: string;
    name: string;
    language: Language;
    code: string;
    createdAt: number;
}

const KEY = 'shaderhub:snippets';

function parse(text: string | null): LocalSnippet[] {
    try {
        const list: unknown = JSON.parse(text ?? '[]');
        return Array.isArray(list) ? list.filter((item): item is LocalSnippet => typeof item?.id === 'string' && typeof item.name === 'string' && typeof item.code === 'string' && LANGUAGES.includes(item.language)) : [];
    } catch {
        return [];
    }
}

let read: { text: string | null; list: LocalSnippet[] } = { text: null, list: [] };
const listeners = new Set<() => void>();

/** Newest first. The same array while nothing changes. */
export function listSnippets(): LocalSnippet[] {
    let text: string | null = null;
    try {
        text = localStorage.getItem(KEY);
    } catch {
        // Without storage there are none
    }
    if (text !== read.text) read = { text, list: parse(text) };
    return read.list;
}

/** Returns false when the browser refuses to store it. */
function write(list: LocalSnippet[]): boolean {
    try {
        localStorage.setItem(KEY, JSON.stringify(list));
    } catch {
        return false;
    }
    listeners.forEach((listener) => listener());
    return true;
}

export const saveSnippet = (snippet: Omit<LocalSnippet, 'id' | 'createdAt'>) => write([{ ...snippet, id: createId(), createdAt: Date.now() }, ...listSnippets()]);
export const deleteSnippet = (id: string) => write(listSnippets().filter((snippet) => snippet.id !== id));
/** Undoes deleteSnippet. */
export const restoreSnippet = (snippet: LocalSnippet) => write([...listSnippets(), snippet].sort((a, b) => b.createdAt - a.createdAt));

function subscribe(listener: () => void) {
    // Another tab can save one too
    window.addEventListener('storage', listener);
    listeners.add(listener);
    return () => {
        window.removeEventListener('storage', listener);
        listeners.delete(listener);
    };
}

export const useLocalSnippets = () => useSyncExternalStore(subscribe, listSnippets);

const CONSTANT = /^(?:const|override|alias|#define)\b/;

/** What a saved snippet defines, or nothing when it is only some lines to put at the cursor. */
export function definitionsOf({ code, language }: Pick<LocalSnippet, 'code' | 'language'>): Definition[] {
    const definitions = readDefinitions(code, language);
    const isLibrary = definitions.some(({ kind }) => kind !== 'value') || definitions.every(({ signature }) => CONSTANT.test(signature));
    return isLibrary ? definitions : [];
}

/** The selected code, without the space around it, and with the functions of the same shader that it needs. */
export function snippetFrom(selected: string, around: Definition[], language: Language): { code: string; extra: string[] } {
    const lines = selected.replace(/^(?:[ \t]*\n)+/, '').trimEnd().split('\n');
    // The first line can be selected from its first letter, so the others decide
    const indents = (lines.length > 1 ? lines.slice(1) : lines).filter((line) => line.trim()).map((line) => /^\s*/.exec(line)![0].length);
    const indent = indents.length ? Math.min(...indents) : 0;
    const own = definitionsOf({ code: selected, language });
    if (!own.length) return { code: lines.map((line, i) => (i ? line.slice(indent) : line.trimStart())).join('\n'), extra: [] };

    const names = new Set(own.map(({ name }) => name));
    const library = new Map(around.filter(({ name }) => !names.has(name) && !catalog(language).has(name)).map((definition) => [definition.name, definition]));
    const extra = collect(own.flatMap(({ code }) => [...namesIn(code)]), library);
    return { code: [...extra, ...own].map(({ code }) => code).join('\n\n'), extra: extra.map(({ name }) => name) };
}

/** Everything that can be added to a shader: what comes with ShaderHub, and what was saved here. */
export function fullLibrary(language: Language): Library {
    const own = listSnippets().filter((snippet) => snippet.language === language);
    // The oldest first, so the newest one wins when two have the same name
    return new Map([...catalog(language), ...own.toReversed().flatMap((snippet) => definitionsOf(snippet).map((definition) => [definition.name, definition] as const))]);
}
