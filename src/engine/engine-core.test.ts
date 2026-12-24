import { describe, expect, it } from 'vitest';
import { MODELS } from '@/format/project';
import { createPass } from '@/format/templates';
import { compose, declaresVaryings, dedupe, locate } from './compose';
import { createGeometry, VERTEX_FLOATS } from './geometry';
import { composeGlsl, parseInfoLog } from './webgl/source';
import { composeWgsl } from './webgpu/source';

const lineOf = (code: string, text: string) => code.split('\n').findIndex((line) => line.includes(text)) + 1;

describe('compose and locate', () => {
    const source = compose([{ text: 'engine\nengine' }, { text: 'a\nb', passId: 'common' }, { text: 'c\nd\ne', passId: 'image' }, { text: 'engine' }]);

    it('maps each line to the pass that wrote it', () => {
        expect(source.code.split('\n')).toHaveLength(8);
        expect(locate(source, 'image', 3, 5, 'x')).toMatchObject({ passId: 'common', line: 1, column: 5 });
        expect(locate(source, 'image', 7, 1, 'x')).toMatchObject({ passId: 'image', line: 3 });
    });

    it('sends errors in engine code to the pass being compiled', () => {
        expect(locate(source, 'image', 8, 4, 'x')).toMatchObject({ passId: 'image', line: 1, column: 1 });
        expect(locate(source, 'image', 0, 0, 'x')).toMatchObject({ passId: 'image', line: 1 });
    });

    it('drops repeated errors', () => {
        const error = locate(source, 'image', 3, 1, 'x');
        expect(dedupe([error, { ...error }, { ...error, line: 2 }])).toHaveLength(2);
    });

    it('locates user lines in real WGSL and GLSL sources', () => {
        const common = createPass('common', 'Common', 'wgsl');
        const wgsl = createPass('mesh', 'Mesh', 'wgsl');
        const inWgsl = composeWgsl(wgsl, common);
        expect(locate(inWgsl, '', lineOf(inWgsl.code, 'fn mainFragment'), 1, '')).toMatchObject({ passId: wgsl.id, line: lineOf(wgsl.code, 'fn mainFragment') });
        expect(locate(inWgsl, '', lineOf(inWgsl.code, 'const PI'), 1, '')).toMatchObject({ passId: common.id, line: 2 });

        const glsl = createPass('mesh', 'Mesh', 'glsl');
        for (const source of Object.values(composeGlsl(glsl, undefined))) {
            expect(locate(source, '', lineOf(source.code, 'vec4 mainFragment'), 1, '')).toMatchObject({ passId: glsl.id, line: lineOf(glsl.code, 'vec4 mainFragment') });
        }
    });
});

describe('custom Varyings', () => {
    it('are detected in code but not in comments', () => {
        expect(declaresVaryings('struct Varyings { x : f32 }')).toBe(true);
        expect(declaresVaryings('// struct Varyings {')).toBe(false);
        expect(declaresVaryings('/* struct Varyings\n */ struct VaryingsToo {}')).toBe(false);
    });

    it('replace the default ones', () => {
        const pass = { ...createPass('mesh', 'Mesh', 'wgsl'), code: 'struct Varyings { mine : f32 }' };
        expect(composeWgsl(pass, undefined).code.match(/struct Varyings\b/g)).toHaveLength(1);
        expect(composeGlsl(pass, undefined).vertex.code.match(/struct Varyings\b/g)).toHaveLength(1);
    });
});

describe('parseInfoLog', () => {
    it('reads each error and its line', () => {
        expect(parseInfoLog("ERROR: 0:12: 'foo' : undeclared identifier\nERROR: 0:14: '' : syntax error\n\0")).toEqual([
            { line: 12, message: "'foo' : undeclared identifier" },
            { line: 14, message: "'' : syntax error" }
        ]);
    });

    it('keeps logs in an unknown format, and ignores empty ones', () => {
        expect(parseInfoLog('something broke')).toEqual([{ line: 0, message: 'something broke' }]);
        expect(parseInfoLog('\0')).toEqual([]);
    });
});

describe.each(MODELS)('%s geometry', (model) => {
    const { vertices, indices } = createGeometry(model);
    const vertex = (i: number) => Array.from(vertices.subarray(i * VERTEX_FLOATS, (i + 1) * VERTEX_FLOATS));

    it('has unit normals and valid indices', () => {
        const count = vertices.length / VERTEX_FLOATS;
        expect(indices.every((index) => index < count)).toBe(true);
        for (let i = 0; i < count; i++) expect(Math.hypot(...vertex(i).slice(3, 6))).toBeCloseTo(1, 4);
    });

    it('winds every triangle towards its normal', () => {
        let wrong = 0;
        for (let i = 0; i < indices.length; i += 3) {
            const [a, b, c] = [vertex(indices[i]), vertex(indices[i + 1]), vertex(indices[i + 2])];
            const [u, v] = [b, c].map((p) => [p[0] - a[0], p[1] - a[1], p[2] - a[2]]);
            const cross = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
            // Sphere poles collapse to a line: they have no direction
            if (Math.hypot(...cross) > 1e-9 && cross[0] * a[3] + cross[1] * a[4] + cross[2] * a[5] <= 0) wrong++;
        }
        expect(wrong).toBe(0);
    });
});

describe('uniforms of a pass', () => {
    const uniforms = [
        { name: 'iSize', type: 'float' as const, value: [1], min: 0, max: 1 },
        { name: 'iTint', type: 'color' as const, value: [1, 0, 0], min: 0, max: 1 }
    ];

    it('are declared with plain names in both languages, without moving the code', () => {
        const wgsl = { ...createPass('image', 'Image', 'wgsl'), uniforms };
        const inWgsl = composeWgsl(wgsl, undefined);
        expect(inWgsl.code).toContain('var<private> iTint : vec3f;');
        expect(inWgsl.code).toContain('iSize = uniforms_[0].x; iTint = uniforms_[1].xyz;');
        expect(locate(inWgsl, '', lineOf(inWgsl.code, 'fn mainImage'), 1, '')).toMatchObject({ passId: wgsl.id, line: 1 });

        const glsl = { ...createPass('image', 'Image', 'glsl'), uniforms };
        const { fragment } = composeGlsl(glsl, undefined);
        expect(fragment.code).toContain('uniform float iSize;\nuniform vec3 iTint;');
        expect(locate(fragment, '', lineOf(fragment.code, 'vec4 mainImage'), 1, '')).toMatchObject({ passId: glsl.id, line: 1 });
    });

    it('only relax the uniformity check when there are some', () => {
        expect(composeWgsl(createPass('image', 'Image', 'wgsl'), undefined).code).not.toContain('diagnostic(');
    });
});
