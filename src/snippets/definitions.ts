import type { Language } from '@/format/project';

/** Finds what a piece of code defines, what each part needs, and where to add more. */

export interface Definition {
    name: string;
    kind: 'function' | 'value' | 'struct';
    /** As it is written, with the comments right above it. */
    code: string;
    /** Those comments, as text. */
    description: string;
    /** What goes before the body. */
    signature: string;
    /** The names of the parameters of a function. */
    parameters: string[];
    /** Where it is, with its comments. */
    from: number;
    to: number;
}

/** The same code with spaces instead of comments, so every position stays the same. */
export const blankComments = (code: string) => code.replace(/\/\*[\s\S]*?(\*\/|$)|\/\/.*/g, (comment) => comment.replace(/[^\n]/g, ' '));

const HEADS: Record<Language, [RegExp, Definition['kind']][]> = {
    wgsl: [
        [/^(?:@\w+(?:\([^)]*\))?\s*)*fn\s+(\w+)/, 'function'],
        [/^struct\s+(\w+)/, 'struct'],
        [/^(?:const|override|alias|(?:@\w+(?:\([^)]*\))?\s*)*var(?:<[^>]*>)?)\s+(\w+)/, 'value']
    ],
    glsl: [
        [/^struct\s+(\w+)/, 'struct'],
        [/^(?:(?:highp|mediump|lowp)\s+)?\w+\s+(\w+)\s*\(/, 'function'],
        [/^(?:(?:const|uniform|highp|mediump|lowp|flat|in|out)\s+)*\w+\s+(\w+)/, 'value']
    ]
};

/** Everything at the top level, in order: from its first character to its last one. */
function topLevel(blank: string): { from: number; to: number }[] {
    const parts: { from: number; to: number }[] = [];
    let from = -1;
    let depth = 0;
    for (let i = 0; i < blank.length; i++) {
        const char = blank[i];
        if (from === -1) {
            if (/[\s;]/.test(char)) continue;
            from = i;
            if (char === '#') {
                // A directive goes on while its lines end in a backslash
                const end = /(?<!\\)(?:\n|$)/.exec(blank.slice(i))!.index;
                parts.push({ from, to: i + end });
                i += end;
                from = -1;
                continue;
            }
        }
        if ('{(['.includes(char)) depth++;
        else if ('})]'.includes(char)) depth = Math.max(depth - 1, 0);
        const closes = char === '}' && depth === 0 && !/^\s*;/.test(blank.slice(i + 1, i + 20));
        // An initializer such as "= vec3[]{...}" goes on until its semicolon
        if ((char === ';' && depth === 0) || closes) {
            parts.push({ from, to: i + 1 });
            from = -1;
        }
    }
    if (from !== -1) parts.push({ from, to: blank.trimEnd().length });
    return parts;
}

export function readDefinitions(code: string, language: Language): Definition[] {
    const blank = blankComments(code);
    return topLevel(blank).flatMap(({ from, to }) => {
        const text = blank.slice(from, to);
        const define = /^#define\s+(\w+)/.exec(text);
        const [name, kind] = define ? [define[1], 'value' as const] : (HEADS[language].map(([head, kind]) => [head.exec(text)?.[1], kind] as const).find(([name]) => name) ?? []);
        if (!name || !kind) return [];

        const line = code.lastIndexOf('\n', from - 1) + 1;
        const start = commentsAbove(code, line);
        const signature = kind === 'function' ? code.slice(from, from + text.indexOf('{')).trim() : code.slice(from, to).replace(/;$/, '');
        const list = kind === 'function' ? parametersOf(text, name) : '';
        const parameters = splitList(list).map((parameter) => (language === 'wgsl' ? /(\w+)\s*:/ : /(\w+)\s*(?:\[[^\]]*\])?$/).exec(parameter)?.[1] ?? '');
        const description = code.slice(start, line).replace(/^[ \t]*\/\/ ?/gm, '').trim();
        return [{ name, kind, code: code.slice(start === line ? from : start, to), description, signature, parameters: parameters.filter(Boolean), from: start === line ? from : start, to }];
    });
}

/** Where the comments that touch a line start, or that same line. */
function commentsAbove(code: string, line: number): number {
    let start = line;
    while (start > 0) {
        const previous = code.lastIndexOf('\n', start - 2) + 1;
        if (!/^[ \t]*\/\//.test(code.slice(previous, start))) break;
        start = previous;
    }
    return start;
}

/** What is between the parentheses that follow a name. */
function parametersOf(text: string, name: string): string {
    const from = text.indexOf('(', text.search(new RegExp(`\\b${name}\\s*\\(`))) + 1;
    let depth = 1;
    for (let i = from; i < text.length; i++) {
        if (text[i] === '(') depth++;
        if (text[i] === ')' && --depth === 0) return text.slice(from, i);
    }
    return '';
}

/** Splits at the commas that are not inside anything. */
function splitList(list: string): string[] {
    const parts = [''];
    let depth = 0;
    for (const char of list) {
        if ('(<['.includes(char)) depth++;
        if (')>]'.includes(char)) depth--;
        if (char === ',' && depth === 0) parts.push('');
        else parts[parts.length - 1] += char;
    }
    return parts.map((part) => part.trim()).filter(Boolean);
}

/** Every name that some code mentions. Fields such as p.x are not names. */
export const namesIn = (code: string) => new Set(Array.from(blankComments(code).matchAll(/(?<![.\w])[A-Za-z_]\w*/g), ([name]) => name));

export type Library = ReadonlyMap<string, Definition>;

/** What has to be added to be able to use some names: they and what they need, each one after what it needs. */
export function collect(names: Iterable<string>, library: Library, present: ReadonlySet<string> = new Set()): Definition[] {
    const found = new Set<Definition>();
    const seen = new Set(present);
    const visit = (name: string) => {
        const definition = library.get(name);
        if (!definition || seen.has(name)) return;
        seen.add(name);
        for (const other of namesIn(definition.code)) visit(other);
        found.add(definition);
    };
    for (const name of names) visit(name);
    return [...found];
}

/** Adds definitions right above the function where someone is writing: GLSL only knows what comes before. */
export function insertion(code: string, at: number, definitions: Definition[], language: Language): { from: number; to: number; insert: string } | null {
    if (!definitions.length) return null;
    const text = definitions.map((definition) => definition.code).join('\n\n');
    const next = readDefinitions(code, language).find(({ kind, to }) => kind !== 'value' && to >= at);
    if (next) return { from: next.from, to: next.from, insert: `${text}\n\n` };
    const end = code.trimEnd().length;
    return { from: end, to: code.length, insert: `${end ? '\n\n' : ''}${text}\n` };
}
