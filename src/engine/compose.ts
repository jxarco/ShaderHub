import type { Diagnostic } from './types';

/** Joins engine code and user code, remembering where each user line came from. */

export interface SourcePart {
    text: string;
    /** Set for user code. */
    passId?: string;
}

interface Segment {
    passId: string;
    /** First line in the full source, 1-based. */
    start: number;
    lines: number;
}

export interface ComposedSource {
    code: string;
    segments: Segment[];
}

export function compose(parts: SourcePart[]): ComposedSource {
    const segments: Segment[] = [];
    const texts: string[] = [];
    let line = 1;
    for (const { text, passId } of parts) {
        const lines = text.split('\n').length;
        if (passId) segments.push({ passId, start: line, lines });
        texts.push(text);
        line += lines;
    }
    return { code: texts.join('\n'), segments };
}

/** Errors in engine code are almost always a missing entry point, so they go to the pass itself. */
export function locate(source: ComposedSource, ownerId: string, line: number, column: number, message: string): Diagnostic {
    const segment = source.segments.find(({ start, lines }) => line >= start && line < start + lines);
    return segment
        ? { passId: segment.passId, line: line - segment.start + 1, column: Math.max(column, 1), message }
        : { passId: ownerId, line: 1, column: 1, message };
}

/** The same Common error shows up once per pass that includes it. */
export function dedupe(diagnostics: Diagnostic[]): Diagnostic[] {
    const seen = new Set<string>();
    return diagnostics.filter(({ passId, line, column, message }) => {
        const key = `${passId}:${line}:${column}:${message}`;
        return !seen.has(key) && seen.add(key);
    });
}

const stripComments = (code: string) => code.replace(/\/\*[\s\S]*?\*\/|\/\/.*/g, '');

/** A pass can replace the default Varyings by declaring its own. */
export const declaresVaryings = (code: string) => /\bstruct\s+Varyings\b/.test(stripComments(code));
