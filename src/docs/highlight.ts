import { wordKinds, type WordKind } from '@/editor/vocabulary';
import type { Language } from '@/format/project';

export type TokenKind = WordKind | 'comment' | 'number';
export interface Token {
    text: string;
    /** Null for everything without a color of its own. */
    kind: TokenKind | null;
}

const TOKEN = /(\/\/.*|\/\*[\s\S]*?\*\/)|([#@][a-zA-Z_]+)|(\.[a-zA-Z_]\w*)|(0[xX][\da-fA-F]+[iu]?|(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?[fhiuFU]?)|([a-zA-Z_]\w*)/g;
const KINDS = { wgsl: wordKinds('wgsl'), glsl: wordKinds('glsl') };

/** Colors code that nobody edits, without loading the code editor. */
export function highlight(code: string, language: Language): Token[] {
    const tokens: Token[] = [];
    const add = (text: string, kind: TokenKind | null) => {
        const last = tokens.at(-1);
        if (last && last.kind === kind) last.text += text;
        else if (text) tokens.push({ text, kind });
    };
    let from = 0;
    for (const match of code.matchAll(TOKEN)) {
        const [text, comment, directive, field, number, word] = match;
        add(code.slice(from, match.index), null);
        from = match.index + text.length;
        add(text, comment ? 'comment' : directive ? 'keyword' : field ? null : number ? 'number' : (KINDS[language].get(word) ?? null));
    }
    add(code.slice(from), null);
    return tokens;
}
