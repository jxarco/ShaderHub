import { describe, expect, it } from 'vitest';
import { resolveProject } from '@/engine/declared';
import { composeGlsl } from '@/engine/webgl/source';
import { composeWgsl } from '@/engine/webgpu/source';
import { editRange, editValue, readDeclarations, writeDeclaration, writeImage, type Edit, type ValueDeclaration } from './declarations';
import { emptyChannels, type Language, type Pass, type Project, type Uniform } from './project';

const read = (code: string, language: Language = 'glsl') => readDeclarations(code, language);
const value = (code: string, language: Language = 'glsl') => (read(code, language)[0] as ValueDeclaration).uniform;
const apply = (code: string, { from, to, insert }: Edit) => code.slice(0, from) + insert + code.slice(to);
const set = (code: string, next: number[], language: Language = 'glsl') => apply(code, editValue(read(code, language)[0] as ValueDeclaration, next, language));

describe('values', () => {
    it.each<[string, Partial<Uniform>]>([
        ['uniform float a; // 1.0, [0.0, 5.0]', { type: 'float', value: [1], min: 0, max: 5 }],
        ['uniform float a; //2 [1, 3, 0.5] how fast it goes', { value: [2], min: 1, max: 3, step: 0.5 }],
        ['uniform float a = 0.5; //[0.0, 5.0]', { value: [0.5], max: 5 }],
        ['uniform highp float a;', { value: [0], min: 0, max: 1 }],
        ['uniform float a; // how fast it goes', { value: [0], min: 0, max: 1 }],
        ['uniform float a; // [2, 3]', { value: [2] }],
        ['uniform float a; // -3', { value: [-3], min: -6, max: 6 }],
        ['uniform int a; //1, [0, 2] {off, wrap, mirror}', { type: 'int', value: [1], min: 0, max: 2, step: 1, labels: ['off', 'wrap', 'mirror'] }],
        ['uniform bool a; // true', { type: 'bool', value: [1], min: 0, max: 1 }],
        ['uniform vec2 a; //1, 0 [-1, 1] ring', { type: 'vec2', value: [1, 0], min: -1, max: 1 }],
        ['uniform vec3 a = vec3(0.5); // [0, 2]', { type: 'vec3', value: [0.5, 0.5, 0.5], max: 2 }],
        ['uniform vec3 a; // 1.0, 0.5, 0.2 color', { type: 'color', value: [1, 0.5, 0.2], min: 0, max: 1 }]
    ])('%s', (code, expected) => expect(value(code)).toMatchObject({ name: 'a', ...expected }));

    it('has the same comments in WGSL', () => {
        expect(value('var<uniform> a : f32; // 1.0, [0, 5]', 'wgsl')).toMatchObject({ type: 'float', value: [1], max: 5 });
        expect(value('var < uniform > a: vec3<f32> ; // 1, 0, 0 color', 'wgsl')).toMatchObject({ type: 'color', value: [1, 0, 0] });
        expect(value('var<uniform> a : i32;', 'wgsl')).toMatchObject({ type: 'int', value: [0], max: 10 });
    });

    it('only reads what is a declaration', () => {
        expect(read('// uniform float a;\n/* uniform float b;\nuniform float c; */\nuniform mat4 d;\nfloat uniform_e;')).toEqual([]);
        expect(read('var<private> a : f32;\nfn f() {\n    var b : f32;\n}\n@group(0) @binding(9) var<uniform> c : f32;', 'wgsl')).toEqual([]);
        // What follows in the same line stays
        expect(read('uniform float a; float f() { return a; } // 2')).toMatchObject([{ to: 16, uniform: { value: [0] } }]);
        expect(read('void f() {\n    if (true) { }\n}\n  uniform float a;')).toMatchObject([{ name: 'a', line: 4 }]);
    });

    it('explains what does not work', () => {
        expect(read('uniform float a = 1.0 / 3.0;')).toMatchObject([{ kind: 'broken', problem: expect.stringMatching(/has to be a number/) }]);
        expect(read('var<uniform> a : mat4x4f;', 'wgsl')).toMatchObject([{ kind: 'broken', problem: expect.stringMatching(/cannot be mat4x4f/) }]);
        // Written for other places, where the ones of the engine have to be declared
        expect(read('uniform float iTime;')).toMatchObject([{ kind: 'broken', problem: '' }]);
    });
});

describe('images', () => {
    const channel = (code: string, language: Language = 'glsl') => {
        const [declaration] = read(code, language);
        return declaration.kind === 'image' ? declaration.channel : declaration;
    };
    it('reads the address and its options', () => {
        expect(channel('uniform sampler2D a; //https://example.com/a.png')).toEqual({ kind: 'texture', asset: 'https://example.com/a.png', filter: 'mipmap', wrap: 'repeat' });
        expect(channel('uniform sampler2D a; // https://example.com/a.png?b=1#c [nearest clamp]')).toMatchObject({ asset: 'https://example.com/a.png?b=1#c', filter: 'nearest', wrap: 'clamp' });
        expect(channel('var a : texture_2d<f32>; // https://example.com/a.png', 'wgsl')).toMatchObject({ asset: 'https://example.com/a.png' });
        expect(channel('uniform sampler2D a; // noise')).toMatchObject({ asset: 'builtin:noise' });
    });
    it('explains what does not work', () => {
        for (const comment of ['', ' // ', ' // a photo', ' // file:///a.png', ' // javascript:alert(1)', ' // https://']) expect(channel(`uniform sampler2D a;${comment}`)).toMatchObject({ kind: 'broken' });
    });
});

describe('cubemaps', () => {
    const channel = (code: string, language: Language = 'glsl') => {
        const [declaration] = read(code, language);
        return declaration.kind === 'image' ? declaration.channel : declaration;
    };
    it('reads an address in both languages', () => {
        const sky = { kind: 'cubemap', asset: 'https://example.com/sky.jpg?a=1' };
        expect(channel('uniform samplerCube a; // https://example.com/sky.jpg?a=1 the sky')).toEqual(sky);
        expect(channel('var a : texture_cube < f32 >; //https://example.com/sky.jpg?a=1', 'wgsl')).toEqual(sky);
        expect(channel('uniform samplerCube a; // https://example.com/{px,nx,py,ny,pz,nz}.png')).toEqual({ kind: 'cubemap', asset: 'https://example.com/{px,nx,py,ny,pz,nz}.png' });
        expect(channel(writeImage('a', 'https://example.com/sky.jpg?a=1', 'wgsl', 'cubemap'), 'wgsl')).toEqual(sky);
    });
    it('explains what does not work', () => {
        for (const comment of ['', ' // ', ' // webcam', ' // noise', ' // https://']) expect(channel(`uniform samplerCube a;${comment}`)).toMatchObject({ kind: 'broken' });
        expect(channel('uniform samplerCube a; // https://example.com/sky.HDR?x')).toMatchObject({ problem: expect.stringMatching(/^\.hdr images do not work yet/) });
    });
});

describe('writing', () => {
    it('changes only the value', () => {
        expect(set('uniform float a; // 1.0, [0.0, 5.0] speed', [2.34567])).toBe('uniform float a; // 2.346, [0.0, 5.0] speed');
        expect(set('uniform float a = 0.5; //[0.0, 5.0]', [2])).toBe('uniform float a = 2.0; //[0.0, 5.0]');
        expect(set('uniform vec2 a = vec2(0.5, 1.0); // [0, 2]', [1, 0])).toBe('uniform vec2 a = vec2(1.0, 0.0); // [0, 2]');
        expect(set('uniform int a; //1 {x, y, z}', [2])).toBe('uniform int a; //2 {x, y, z}');
        expect(set('var<uniform> a : bool; // true', [0], 'wgsl')).toBe('var<uniform> a : bool; // false');
        expect(set('uniform vec3 a; // 1, 1, 1 color', [0.25, 0, 1])).toBe('uniform vec3 a; // 0.25, 0.0, 1.0 color');
    });
    it('leaves the range written, so it does not move with the value', () => {
        expect(set('uniform float a;', [0.5])).toBe('uniform float a; // 0.5, [0.0, 1.0]');
        expect(set('uniform float a; // 3', [5])).toBe('uniform float a; // 5.0, [0.0, 6.0]');
        expect(set('uniform float a; // how fast', [0.5])).toBe('uniform float a; // 0.5, [0.0, 1.0] how fast');
    });
    it('changes the range', () => {
        const limit = (code: string) => apply(code, editRange(read(code)[0] as ValueDeclaration, { min: -1, max: 2 }, 'glsl'));
        expect(limit('uniform float a; // 1.0, [0, 5] x')).toBe('uniform float a; // 1.0, [-1.0, 2.0] x');
        expect(limit('uniform float a; // 1.0')).toBe('uniform float a; // 1.0, [-1.0, 2.0]');
        expect(limit('uniform float a = 1.0;')).toBe('uniform float a = 1.0; // [-1.0, 2.0]');
        expect(limit('uniform float a = 1.0; // x')).toBe('uniform float a = 1.0; // [-1.0, 2.0] x');
    });
    it.each(['glsl', 'wgsl'] as const)('writes what it can read in %s', (language) => {
        const uniforms: Uniform[] = [
            { name: 'a', type: 'float', value: [0.5], min: 0, max: 1 },
            { name: 'a', type: 'int', value: [3], min: 0, max: 10, step: 1 },
            { name: 'a', type: 'bool', value: [1], min: 0, max: 1, step: 1 },
            { name: 'a', type: 'color', value: [1, 0.5, 0], min: 0, max: 1 },
            { name: 'a', type: 'vec4', value: [1, 2, 3, 4], min: 0, max: 8 }
        ];
        for (const uniform of uniforms) expect(value(writeDeclaration(uniform, language), language)).toEqual(uniform);
    });
});

describe('in a project', () => {
    const pass = (type: Pass['type'], code: string, more: Partial<Pass> = {}): Pass => ({ id: type, type, name: type, code, channels: emptyChannels(), ...more });
    const project = (language: Language, ...passes: Pass[]): Project => ({ version: 2, id: 'p', name: '', language, passes, updatedAt: 0 });

    it('reaches every pass from Common, and keeps the lines in their place', () => {
        const common = 'uniform float speed; // 2.0\nuniform sampler2D photo; // noise\nfloat twice() { return speed * 2.0; }';
        const image = '\nuniform int mode; // 1\nvec4 mainImage(vec2 a, vec2 b) { return texture(photo, a) * twice(); }';
        const { project: resolved, diagnostics } = resolveProject(project('glsl', pass('common', common), pass('image', image, { uniforms: [{ name: 'old', type: 'float', value: [1], min: 0, max: 1 }] })));
        expect(diagnostics).toEqual([]);
        const [shared, main] = resolved.passes;
        expect(main.uniforms?.map(({ name }) => name)).toEqual(['old', 'speed', 'mode']);
        expect(main.channels[4]).toMatchObject({ asset: 'builtin:noise' });
        expect([shared.code, main.code].map((code) => code.split('\n').length)).toEqual([3, 3]);
        const { code } = composeGlsl(main, shared).fragment;
        expect(code).toContain('#define photo iChannel4');
        expect(code.match(/uniform float speed;/g)).toHaveLength(1);
        expect(code.match(/uniform int mode;/g)).toHaveLength(1);
    });

    it('compiles the same code whatever the value is', () => {
        for (const [language, line] of [['glsl', 'uniform float a; // '], ['wgsl', 'var<uniform> a : f32; // ']] as const) {
            const code = (number: string) => {
                const [main] = resolveProject(project(language, pass('image', `${line}${number}, [0, 5]`))).project.passes;
                return language === 'glsl' ? composeGlsl(main, undefined).fragment.code : composeWgsl(main, undefined).code;
            };
            expect(code('1')).toBe(code('2.345'));
        }
    });

    it('names images in WGSL, and converts whole numbers and switches', () => {
        const [main] = resolveProject(project('wgsl', pass('image', 'var photo : texture_2d<f32>; // noise\nvar<uniform> n : i32;\nvar<uniform> on : bool;\nfn f() -> vec4f { return textureLoad(photo, vec2i(n), 0); }'))).project.passes;
        const { code } = composeWgsl(main, undefined);
        expect(code).toContain('textureLoad(iChannel4, vec2i(n), 0)');
        expect(code).toContain('n = i32(uniforms_[0].x); on = uniforms_[1].x > 0.5;');
    });

    it('gives cubemaps their own type', () => {
        const [glsl] = resolveProject(project('glsl', pass('image', 'uniform samplerCube sky; // https://example.com/a.jpg'))).project.passes;
        expect(composeGlsl(glsl, undefined).fragment.code).toMatch(/uniform samplerCube iChannel4;[^]*#define sky iChannel4/);
        const [wgsl] = resolveProject(project('wgsl', pass('image', 'var sky : texture_cube<f32>; // https://example.com/a.jpg'))).project.passes;
        expect(composeWgsl(wgsl, undefined)).toMatchObject({ code: expect.stringMatching(/iChannel4 : texture_cube<f32>/), shapes: expect.arrayContaining(['cube']) });
    });

    it('reports each mistake once, where it is', () => {
        const { diagnostics } = resolveProject(project('glsl', pass('common', '\nuniform sampler2D a;'), pass('buffer', 'uniform float b;\nuniform float b;'), pass('image', '')));
        expect(diagnostics.map(({ passId, line }) => [passId, line])).toEqual([['common', 2], ['buffer', 2]]);
    });
});
