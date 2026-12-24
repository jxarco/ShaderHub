import { evaluate } from '@/engine/webgpu/preprocess';

/** Splits HLSL into tokens and runs its preprocessor: macros with and without parameters, conditions and #include. */

export class HlslError extends Error {
    /** The file and the function it happened in, once they are known. */
    source?: string;
    functionName?: string;

    constructor(
        message: string,
        /** 1-based. */
        readonly line: number
    ) {
        super(message);
    }
}

export interface Token {
    kind: 'name' | 'number' | 'symbol' | 'end';
    text: string;
    line: number;
    /** Comments right before it, without their marks. */
    comments?: string[];
    /** First of its line, not counting lines joined with a backslash. */
    first?: boolean;
    /** No space before it, which is what tells `#define A(x)` from `#define A (x)`. */
    glued?: boolean;
    /** Macros it came from: they do not expand again. */
    hidden?: ReadonlySet<string>;
}

const TOKEN = /(0[xX][\da-fA-F]+|(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)[uUlLfFhH]*|[A-Za-z_]\w*|<<=|>>=|\+\+|--|&&|\|\||::|##|(?:<<|>>|[-+*/%&|^=!<>])=?|"[^"\n]*"|\S/y;

export function tokenize(source: string): Token[] {
    const text = source.replace(/^\uFEFF/, '').replace(/\r\n?/g, '\n');
    const tokens: Token[] = [];
    let at = 0;
    let line = 1;
    let first = true;
    let glued = false;
    let comments: string[] = [];
    while (at < text.length) {
        const char = text[at];
        if (char === '\n') {
            line++;
            first = true;
            glued = false;
            at++;
        } else if (/\s/.test(char)) {
            glued = false;
            at++;
        } else if (char === '\\' && /^\\[ \t]*\n/.test(text.slice(at, at + 40))) {
            at = text.indexOf('\n', at) + 1;
            line++;
            glued = false;
        } else if (text.startsWith('//', at)) {
            const end = text.indexOf('\n', at);
            comments.push(text.slice(at, end < 0 ? undefined : end).replace(/^\/+\s?/, ''));
            at = end < 0 ? text.length : end;
        } else if (text.startsWith('/*', at)) {
            const end = text.indexOf('*/', at + 2);
            const body = text.slice(at + 2, end < 0 ? undefined : end);
            comments.push(...body.split('\n').map((row) => row.replace(/^\s*\*?\s?/, '')));
            line += body.split('\n').length - 1;
            at = end < 0 ? text.length : end + 2;
            glued = false;
        } else {
            TOKEN.lastIndex = at;
            const match = TOKEN.exec(text)!;
            const kind = match[1] ? 'number' : /^[A-Za-z_]/.test(match[0]) ? 'name' : 'symbol';
            const token: Token = { kind, text: match[0], line, first, glued };
            const words = comments.map((comment) => comment.trimEnd()).filter((comment) => /\w/.test(comment));
            if (words.length) token.comments = words;
            comments = [];
            tokens.push(token);
            at += match[0].length;
            first = false;
            glued = true;
        }
    }
    return tokens;
}

interface Macro {
    /** Null when it takes none, not even empty parentheses. */
    parameters: string[] | null;
    body: Token[];
}

/** Macros defined so far. Files share them, in the order they are read. */
export type Macros = Map<string, Macro>;

const MAX_INCLUDES = 32;

export interface PreprocessOptions {
    macros: Macros;
    /** The text of another file, or null when there is no such file: Unity has its own ones, which are not needed. */
    include?: (path: string) => string | null;
}

export function define(macros: Macros, definition: string) {
    const [name, ...rest] = tokenize(definition);
    macros.set(name.text, readMacro(rest));
}

function readMacro(tokens: Token[]): Macro {
    if (tokens[0]?.text !== '(' || !tokens[0].glued) return { parameters: null, body: tokens };
    const end = tokens.findIndex(({ text }) => text === ')');
    return { parameters: tokens.slice(1, end).filter(({ kind }) => kind === 'name').map(({ text }) => text), body: tokens.slice(end + 1) };
}

/** Runs the directives and expands the macros of a file. */
export function preprocess(source: string, { macros, include }: PreprocessOptions, depth = 0): Token[] {
    const tokens = tokenize(source);
    const result: Token[] = [];
    const branches: { outer: boolean; active: boolean; taken: boolean }[] = [];
    const active = () => branches.at(-1)?.active ?? true;

    for (let at = 0; at < tokens.length; ) {
        if (tokens[at].text !== '#' || !tokens[at].first) {
            let end = at + 1;
            while (end < tokens.length && !(tokens[end].first && tokens[end].text === '#')) end++;
            if (active()) result.push(...expand(tokens.slice(at, end), macros));
            at = end;
            continue;
        }
        let end = at + 1;
        while (end < tokens.length && !tokens[end].first) end++;
        const [directive, ...rest] = tokens.slice(at + 1, end);
        const { line } = tokens[at];
        at = end;
        const name = rest[0]?.text ?? '';
        const test = () => {
            const known: Token[] = [];
            for (let i = 0; i < rest.length; i++) {
                if (rest[i].text !== 'defined') {
                    known.push(rest[i]);
                    continue;
                }
                const wrapped = rest[i + 1]?.text === '(';
                const wanted = rest[i + (wrapped ? 2 : 1)]?.text ?? '';
                known.push({ kind: 'number', text: macros.has(wanted) ? '1' : '0', line });
                i += wrapped ? 3 : 1;
            }
            try {
                return evaluate(expand(known, macros).map(({ text }) => text.replace(/(?<=^\d+)[uUlL]+$/, '')).join(' '), new Map());
            } catch {
                return false;
            }
        };
        const branch = branches.at(-1);
        switch (directive?.text) {
            case 'if':
            case 'ifdef':
            case 'ifndef': {
                const outer = active();
                const passes = outer && (directive.text === 'if' ? test() : macros.has(name) === (directive.text === 'ifdef'));
                branches.push({ outer, active: passes, taken: passes });
                break;
            }
            case 'elif':
            case 'else':
                if (!branch) throw new HlslError(`#${directive.text} without an #if`, line);
                branch.active = branch.outer && !branch.taken && (directive.text === 'else' || test());
                branch.taken ||= branch.active;
                break;
            case 'endif':
                branches.pop();
                break;
            case 'define':
                if (active() && name) macros.set(name, readMacro(rest.slice(1)));
                break;
            case 'undef':
                if (active()) macros.delete(name);
                break;
            case 'include':
            case 'include_with_pragmas': {
                if (!active()) break;
                const path = rest.map(({ text }) => text).join('').replace(/^["<]|[">]$/g, '');
                const text = depth < MAX_INCLUDES ? include?.(path) : null;
                if (text) result.push(...preprocess(text, { macros, include }, depth + 1));
                break;
            }
        }
    }
    return result;
}

function expand(tokens: Token[], macros: Macros): Token[] {
    const result: Token[] = [];
    // A stack in reverse order, because what a macro gives has to be looked at again
    const stack = tokens.toReversed();
    while (stack.length) {
        const token = stack.pop()!;
        const macro = token.kind === 'name' && !token.hidden?.has(token.text) ? macros.get(token.text) : undefined;
        if (!macro || (macro.parameters && stack.at(-1)?.text !== '(')) {
            result.push(token);
            continue;
        }
        const values = macro.parameters && readArguments(stack, token);
        const hidden = new Set([...(token.hidden ?? []), token.text]);
        const body = substitute(macro, values, macros).map((part): Token => ({ ...part, line: token.line, hidden: new Set([...(part.hidden ?? []), ...hidden]), comments: undefined }));
        if (body.length && token.comments) body[0].comments = token.comments;
        stack.push(...body.reverse());
    }
    return result;
}

function readArguments(stack: Token[], macro: Token): Token[][] {
    stack.pop();
    const values: Token[][] = [[]];
    for (let depth = 0; ; ) {
        const token = stack.pop();
        if (!token) throw new HlslError(`${macro.text} is missing a )`, macro.line);
        if (token.text === ')' && depth-- === 0) return values;
        if (token.text === '(') depth++;
        if (token.text === ',' && depth === 0) values.push([]);
        else values.at(-1)!.push(token);
    }
}

function substitute({ parameters, body }: Macro, values: Token[][] | null, macros: Macros): Token[] {
    const result: Token[] = [];
    const valueOf = (token: Token | undefined) => (token?.kind === 'name' && parameters?.includes(token.text) ? (values?.[parameters.indexOf(token.text)] ?? []) : null);
    for (let i = 0; i < body.length; i++) {
        const joins = body[i + 1]?.text === '##';
        const value = valueOf(body[i]);
        result.push(...(value ? (joins ? value : expand(value, macros)) : [body[i]]));
        while (body[i + 1]?.text === '##') {
            const right = valueOf(body[i + 2]) ?? (body[i + 2] ? [body[i + 2]] : []);
            const left = result.pop();
            const text = (left?.text ?? '') + (right[0]?.text ?? '');
            if (text) result.push({ ...(left ?? right[0]), text, kind: /^[A-Za-z_]/.test(text) ? 'name' : 'number' }, ...right.slice(1));
            i += 2;
        }
    }
    return result;
}
