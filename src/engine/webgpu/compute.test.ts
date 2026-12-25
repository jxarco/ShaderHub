import { describe, expect, it } from 'vitest';
import { emptyChannels, type Pass } from '@/format/project';
import { createPass, TEMPLATES } from '@/format/templates';
import { locate } from '../compose';
import { composeWgsl } from './source';

const compute = (code: string): Pass => ({ id: 'c', type: 'compute', name: 'Compute', code, channels: emptyChannels() });
const compile = (code: string, common?: string) => composeWgsl(compute(code), common === undefined ? undefined : { ...compute(common), id: 'common', type: 'common' }, { width: 800, height: 600 });
const MAIN = 'fn mainCompute(id : vec3u) {}';

describe('storage', () => {
    const size = (type: string, more = '') => {
        const { storages, diagnostics } = compile(`${more}\n#storage data ${type}\n${MAIN}`);
        return storages[0]?.size ?? diagnostics[0].message;
    };
    it.each([
        ['f32', 4], ['vec3f', 12], ['array<vec3f, 4>', 64], ['mat3x3f', 48], ['mat4x4<f32>', 64], ['array<atomic<u32>, 10>', 40], ['array<array<vec4f, SCREEN_WIDTH>, SCREEN_HEIGHT>', 800 * 600 * 16],
        ['array<f32, 2 * (3 + 1)>', 32]
    ])('%s takes %i bytes', (type, bytes) => expect(size(type)).toBe(bytes));

    it('knows structs, constants, defines and aliases', () => {
        const struct = 'struct Data { position : vec2f, before : vec2f, mass : f32, }';
        expect(size('array<Data, 2>', struct)).toBe(48);
        expect(size('array<Data, N>', `${struct}\nconst N : u32 = 2u * M;\nconst M = 4;`)).toBe(8 * 24);
        expect(size('array<Data, N>', `${struct}\n#define N 3`)).toBe(3 * 24);
        expect(size('Row', 'alias Row = array<vec2f, 8>;')).toBe(64);
        expect(size('Big', 'struct Big { a : f32, @align(16) b : f32, @size(32) c : f32 }')).toBe(64);
    });
    it('explains what does not work', () => {
        expect(size('array<f32>')).toMatch(/how many/);
        expect(size('Nothing')).toMatch(/no type called Nothing/);
        expect(size('')).toMatch(/a name and a type/);
    });
    it('is only read in the passes that draw', () => {
        const image = { ...createPass('image', 'Image', 'wgsl'), code: '#storage data array<f32, 4>\nfn mainImage(a : vec2f, b : vec2f) -> vec4f { return vec4f(data[0]); }' };
        expect(composeWgsl(image, undefined).code).toContain('var<storage, read> data : array<f32, 4>;');
    });
});

describe('entry points', () => {
    it('reads their groups, in order', () => {
        const { entries, code } = compile(`const G = 8;
#dispatch_once init
#workgroup_count init 4 2
@compute @workgroup_size(G, G)
fn init(@builtin(global_invocation_id) id : vec3u) { }
${MAIN}
@compute @workgroup_size(2) fn last() {
}`);
        expect(entries).toEqual([
            { name: 'init', groupSize: [8, 8, 1], groups: [4, 2, 1], once: true },
            { name: 'computeMain_', groupSize: [16, 16, 1], groups: null, once: false },
            { name: 'last', groupSize: [2, 1, 1], groups: null, once: false }
        ]);
        expect(code).toContain('fn init(@builtin(global_invocation_id) id : vec3u) { readUniforms_(); }');
        expect(code).toContain('fn last() { readUniforms_();');
        expect(code).not.toContain('#');
    });
    it('keeps the lines in their place', () => {
        const source = compile(`#storage a f32\n${MAIN}\nfn other() {}`, '#define X 1\nfn shared() {}');
        const line = (text: string) => source.code.split('\n').findIndex((content) => content.includes(text)) + 1;
        expect(locate(source, '', line('fn other'), 1, '')).toMatchObject({ passId: 'c', line: 3 });
        expect(locate(source, '', line('fn shared'), 1, '')).toMatchObject({ passId: 'common', line: 2 });
    });
    it('needs one', () => expect(compile('fn other() {}').diagnostics).toMatchObject([{ passId: 'c', message: expect.stringMatching(/mainCompute/) }]));
});

it('declares cubemaps with their own type, and adds the functions of the keyboard', () => {
    const [mesh] = TEMPLATES.cubemap.build('wgsl');
    expect(composeWgsl(mesh, undefined)).toMatchObject({ shapes: ['cube', ...Array<string>(11).fill('2d')] });
    const [state] = TEMPLATES.keyboard.build('wgsl');
    expect(composeWgsl(state, undefined).code).toContain('fn keyDown(');
    expect(composeWgsl({ ...state, code: `fn keyDown() {}\n${state.code}` }, undefined).code.match(/fn keyDown\(/g)).toHaveLength(1);
});
