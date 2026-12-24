import { describe, expect, it } from 'vitest';
import { preprocess } from './preprocess';

const run = (...texts: string[]) => {
    const { parts, diagnostics } = preprocess(texts.map((text, i) => ({ text, passId: `p${i}` })));
    return { code: parts.map(({ text }) => text), errors: diagnostics.map(({ passId, line, message }) => `${passId}:${line} ${message}`) };
};
/** What is left, without the blank lines. */
const kept = (text: string) => run(text).code[0].split('\n').map((line) => line.trim()).filter(Boolean);

describe('preprocess', () => {
    it('leaves code without directives alone', () => {
        const parts = [{ text: 'let a = 1; // text', passId: 'a' }];
        expect(preprocess(parts).parts).toBe(parts);
    });

    it('replaces whole names, but not fields, and keeps every line in its place', () => {
        const { code } = run('#define N 5\n#define PI2 (PI * 2.0)\n#define PI 3.14\nlet a = N + v.N + NN;\nlet b = PI2;');
        expect(code[0].split('\n')).toEqual(['', '', '', 'let a = 5 + v.N + NN;', 'let b = (3.14 * 2.0);']);
    });

    it('joins defines that take several lines', () => {
        expect(run('#define DO \\\n  a(); \\\n  b();\nDO\nc();').code[0].split('\n')).toEqual(['', '', '', 'a(); b();', 'c();']);
    });

    it('passes defines from Common to the next pass', () => {
        expect(run('#define N 5', 'N').code).toEqual(['', '5']);
    });

    it('keeps only the branch that applies', () => {
        const code = (n: number) => `#define N ${n}\n#if N == 9\nnine\n#elseif N > 5 && N < 9\nmiddle\n#elif !(N - 1)\none\n#else\nother\n#endif\nend`;
        expect(kept(code(9))).toEqual(['nine', 'end']);
        expect(kept(code(7))).toEqual(['middle', 'end']);
        expect(kept(code(1))).toEqual(['one', 'end']);
        expect(kept(code(3))).toEqual(['other', 'end']);
    });

    it('nests conditions, and ignores directives in code that does not run', () => {
        expect(kept('#if 0\n#define A 1\n#if 1\nx\n#else\ny\n#endif\n#else\nz\n#endif\nA')).toEqual(['z', 'A']);
    });

    it('tells an empty define from one that does not exist', () => {
        expect(kept('#define A\n#ifdef A\nyes\n#endif\n#ifndef B\nno\n#endif\n#if defined(A) && !defined B\nboth\n#endif\n#if B\nnever\n#endif')).toEqual(['yes', 'no', 'both']);
    });

    it('ignores directives inside comments, and comments after a value', () => {
        expect(kept('/*\n#define A 1\n*/\n#define B 2 // two\nA B')).toEqual(['/*', '#define A 1', '*/', 'A 2']);
    });

    it('reports mistakes where they are', () => {
        expect(run('', '#endif\n#if (1\n#endif\n#define F(x) x\n#if 1').errors).toEqual([
            'p1:1 #endif without an #if',
            'p1:2 This condition is not valid: Missing )',
            'p1:4 #define with parameters does not work in WGSL. Write a function instead',
            'p1:5 This #if has no #endif'
        ]);
    });
});
