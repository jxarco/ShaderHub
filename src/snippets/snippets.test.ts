import { describe, expect, it } from 'vitest';
import { LANGUAGES } from '@/format/project';
import { catalog, CONSTANTS } from './catalog';
import { collect, insertion, namesIn, readDefinitions } from './definitions';
import { demoCode, demoIn } from './demo';
import { definitionsOf, snippetFrom } from './local-snippets';
import { searchSnippets, SNIPPETS } from './snippets';

const names = (code: string, language: 'wgsl' | 'glsl') => readDefinitions(code, language).map(({ name }) => name);

describe('reading definitions', () => {
    it('finds what WGSL defines, with its comments', () => {
        const code = `var<uniform> speed : f32; // 1.0
const PI = 3.14;
#define FAST \\
    1

// Turns a point
// around
fn rotate(p : vec2f, angle : f32) -> vec2f { return p; }

struct Hit { t : f32 }
@fragment fn main() -> @location(0) vec4f { if (true) { } return vec4f(); }`;
        expect(names(code, 'wgsl')).toEqual(['speed', 'PI', 'FAST', 'rotate', 'Hit', 'main']);
        const rotate = readDefinitions(code, 'wgsl')[3];
        expect(rotate).toMatchObject({ kind: 'function', description: 'Turns a point\naround', signature: 'fn rotate(p : vec2f, angle : f32) -> vec2f', parameters: ['p', 'angle'] });
        expect(rotate.code).toMatch(/^\/\/ Turns a point\n/);
        expect(code.slice(rotate.from, rotate.to)).toBe(rotate.code);
    });

    it('finds what GLSL defines', () => {
        const code = `uniform float speed;
const float PI = 3.14, TAU = 6.28;
struct Hit { float t; vec3 normal; };
/* float hidden(vec2 p) { } */
highp float noise(in vec2 p, float weights[3]) {
    for (int i = 0; i < 3; i++) { }
    return 0.0;
}
vec4 mainImage(vec2 fragUV, vec2 fragCoord) { return vec4(0.0); }`;
        expect(names(code, 'glsl')).toEqual(['speed', 'PI', 'Hit', 'noise', 'mainImage']);
        expect(readDefinitions(code, 'glsl')[3].parameters).toEqual(['p', 'weights']);
    });

    it('copes with code that is still being written', () => {
        expect(names('float a(vec2 p) { return', 'glsl')).toEqual(['a']);
        expect(readDefinitions('} ) fn', 'wgsl')).toEqual([]);
        expect(readDefinitions('', 'glsl')).toEqual([]);
    });

    it('does not take a comment that belongs to something else', () => {
        const [definition] = readDefinitions('// About the file\n\nfloat a() { return 1.0; }', 'glsl');
        expect(definition.description).toBe('');
    });

    it('does not see names in comments or in fields', () => {
        expect([...namesIn('a.fbm + noise // random')]).toEqual(['a', 'noise']);
    });
});

describe('adding definitions', () => {
    const library = catalog('glsl');
    it('brings what a function needs, before it', () => {
        expect(collect(['fbm2'], library).map(({ name }) => name)).toEqual(['bitsToUnit', 'mixBits', 'bitsOf', 'random2', 'valueNoise2', 'fbm2']);
    });
    it('leaves out what is already there', () => {
        expect(collect(['fbm2', 'valueNoise2'], library, new Set(['valueNoise2'])).map(({ name }) => name)).toEqual(['fbm2']);
        expect(collect(['fbm2'], library, new Set(['fbm2']))).toEqual([]);
    });
    it('goes above the function under the cursor, with its comments', () => {
        const code = 'uniform float a;\n\nfloat one() { return 1.0; }\n\n// The picture\nvec4 mainImage(vec2 uv, vec2 xy) { return vec4(one()); }\n';
        const edit = insertion(code, code.indexOf('return vec4'), collect(['luminance'], library), 'glsl')!;
        expect(edit.from).toBe(code.indexOf('// The picture'));
        expect(edit.insert).toMatch(/^\/\/ How bright[\s\S]*}\n\n$/);
    });
    it('goes after the declarations when the cursor is on them, and at the end when nothing follows', () => {
        const code = 'uniform float a;\nvec4 mainImage(vec2 uv, vec2 xy) { return vec4(1.0); }\n';
        expect(insertion(code, 0, collect(['PI'], library), 'glsl')!.from).toBe(code.indexOf('vec4 mainImage'));
        expect(insertion('const float A = 1.0;\n', 5, collect(['PI'], library), 'glsl')).toMatchObject({ from: 20, to: 21 });
        expect(insertion(code, 0, [], 'glsl')).toBeNull();
    });
});

describe('the catalog', () => {
    it('has the same functions in both languages', () => {
        const shape = (language: 'wgsl' | 'glsl') => [...catalog(language).values()].map(({ name, kind, parameters, description }) => [name, kind, parameters, description.replace(/\b(vec[234]|mat[23])\w*/g, '$1')]);
        expect(shape('wgsl')).toEqual(shape('glsl'));
    });
    it('describes every function', () => {
        expect([...catalog('glsl').values()].filter(({ description }) => !description).map(({ name }) => name)).toEqual([]);
    });
    it('has a card, or a reason not to have one, for every function', () => {
        const shown = new Set([...SNIPPETS.flatMap(({ functions }) => functions), ...CONSTANTS]);
        const used = new Set([...catalog('glsl').values()].flatMap(({ name, code }) => [...namesIn(code)].filter((other) => other !== name)));
        expect([...catalog('glsl').keys()].filter((name) => !shown.has(name) && !used.has(name))).toEqual([]);
        for (const language of LANGUAGES) expect([...shown].filter((name) => !catalog(language).has(name))).toEqual([]);
    });
});

describe('the cards', () => {
    it('have ids of their own, and a demo that uses them', () => {
        expect(new Set(SNIPPETS.map(({ id }) => id)).size).toBe(SNIPPETS.length);
        for (const language of LANGUAGES) {
            for (const snippet of SNIPPETS) {
                const code = demoCode(snippet, language);
                expect(snippet.functions.some((name) => names(code, language).includes(name)), snippet.id).toBe(true);
                expect(names(code, language).filter((name) => name === 'map').length, snippet.id).toBeLessThanOrEqual(1);
            }
        }
    });
    it('write their demos in WGSL', () => {
        expect(demoIn('wgsl', 'vec2 q = rotate2(1.0) * p;\nvec3(atan(q.y, q.x))')).toBe('let q = rotate2(1.0) * p;\nvec3f(atan2(q.y, q.x))');
    });
    it('are found by any word', () => {
        expect(searchSnippets('perlin', null).map(({ id }) => id)).toContain('gradient-noise');
        expect(searchSnippets('  round  BOX ', '3D shapes').map(({ id }) => id)).toEqual(['box-3d']);
        expect(searchSnippets('sdstar', null).map(({ id }) => id)).toContain('star');
        expect(searchSnippets('nothing like this', null)).toEqual([]);
    });
});

describe('saving snippets', () => {
    const code = 'const float SCALE = 2.0;\n\nfloat wave(float x) { return sin(x * SCALE); }\n\n// Draws\nvec4 mainImage(vec2 uv, vec2 xy) {\n    float a = wave(uv.x);\n    if (a > 0.0) {\n        a = 1.0;\n    }\n    return vec4(a);\n}';
    const around = readDefinitions(code, 'glsl');
    it('takes the functions that the selected ones need', () => {
        const saved = snippetFrom(code.slice(code.indexOf('float wave'), code.indexOf('// Draws')), around, 'glsl');
        expect(saved).toEqual({ code: 'const float SCALE = 2.0;\n\nfloat wave(float x) { return sin(x * SCALE); }', extra: ['SCALE'] });
        expect(definitionsOf({ code: saved.code, language: 'glsl' }).map(({ name }) => name)).toEqual(['SCALE', 'wave']);
    });
    it('keeps loose lines as they are, without their indentation', () => {
        const lines = code.slice(code.indexOf('if (a'), code.indexOf('    return vec4'));
        expect(snippetFrom(lines, around, 'glsl')).toEqual({ code: 'if (a > 0.0) {\n    a = 1.0;\n}', extra: [] });
        expect(definitionsOf({ code: 'float a = wave(uv.x);\nfloat b = 1.0;', language: 'glsl' })).toEqual([]);
    });
});
