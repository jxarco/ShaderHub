import { expect, it } from 'vitest';
import { highlight } from './highlight';

const kinds = (code: string, language: 'wgsl' | 'glsl' = 'wgsl') => highlight(code, language).filter(({ kind }) => kind).map(({ text, kind }) => [text, kind]);

it('colors words, numbers, comments and directives', () => {
    expect(kinds('let a = sin(iTime) * 2.0; // fn')).toEqual([['let', 'keyword'], ['sin', 'function'], ['iTime', 'uniform'], ['2.0', 'number'], ['// fn', 'comment']]);
    expect(kinds('@location(0) uv : vec2f')).toEqual([['@location', 'keyword'], ['0', 'number'], ['vec2f', 'typeName']]);
    expect(kinds('vec2 a;', 'glsl')).toEqual([['vec2', 'typeName']]);
});

it('leaves fields alone, and keeps every character', () => {
    expect(kinds('v.length')).toEqual([]);
    const code = '/* a\n b */ fn f(x : f32) -> f32 {\n    return x.y;\n}\n';
    expect(highlight(code, 'wgsl').map(({ text }) => text).join('')).toBe(code);
});
