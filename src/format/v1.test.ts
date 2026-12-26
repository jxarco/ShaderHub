import { describe, expect, it } from 'vitest';
import { parseProject } from './project';
import { decodeV1Id, readV1, type V1Asset } from './v1';

const info = { id: 'abc', name: 'Old', language: 'wgsl' } as const;
const assets: V1Asset[] = [
    { fileId: 'f1', name: 'London', category: 'texture' },
    { fileId: 'f2', name: 'Song', category: 'sound' },
    { fileId: '', url: 'https://example.com/a.mp4', name: 'Clip', category: 'video' },
    { fileId: 'f4', name: 'Square', category: 'cubemap' }
];
const pass = (type: string, name: string, changes = {}) => ({ type, name, codeLines: ['// a', '// b'], channels: [], uniforms: [], ...changes });
const read = (...passes: unknown[]) => readV1({ passes }, info, assets);

describe('readV1', () => {
    it('gives a project that this version can store', () => {
        const project = read(pass('image', 'MainImage'), pass('common', 'Common'))!;
        expect(project.aspect).toBe('wide');
        expect(project.passes.map(({ type, name, code }) => [type, name, code])).toEqual([
            ['common', 'Common', '// a\n// b\n'],
            ['image', 'Image', '// a\n// b\n']
        ]);
        expect(parseProject(JSON.parse(JSON.stringify(project)))).toEqual(project);
    });

    it('connects passes by name, written in either way, and lets a buffer read itself', () => {
        const project = read(pass('buffer', 'BufferA', { channels: ['BufferA', null] }), pass('image', 'MainImage', { channels: [null, { id: 'BufferA', category: 'misc' }] }))!;
        const [buffer, image] = project.passes;
        expect(buffer.channels).toEqual([{ kind: 'pass', passId: buffer.id }, null, null, null]);
        expect(image.channels).toEqual([null, { kind: 'pass', passId: buffer.id }, null, null]);
    });

    it('finds assets by id or by name, wherever they are', () => {
        const [image] = read(pass('image', 'MainImage', { channels: ['Song', 'Keyboard', 'Clip', { id: 'f4', category: 'cubemap' }, 'gone'] }))!.passes;
        expect(image.channels).toEqual([
            { kind: 'sound', asset: 'f2' },
            { kind: 'keyboard' },
            { kind: 'video', asset: 'https://example.com/a.mp4', filter: 'linear', wrap: 'clamp' },
            { kind: 'cubemap', asset: 'f4', flipped: true }
        ]);
        expect(read(pass('image', 'MainImage', { channels: ['gone'] }))!.passes[0].channels[0]).toBeNull();
        const project = read(pass('image', 'MainImage', { channels: ['BufferA', 'Song', 'Clip', 'f4'] }), pass('compute', 'BufferA'))!;
        expect(project.passes.map(({ type }) => type)).toEqual(['compute', 'image']);
        expect(parseProject(JSON.parse(JSON.stringify(project)))).toEqual(project);
    });

    it('reads uniforms and textures', () => {
        const uniforms = [
            { name: 'iSize', value: 2, min: 0, max: 5, step: 0.1 },
            { name: 'iColor', type: 'vec3f', isColor: true, value: [1, 0.5, 0, 1], min: 0, max: 1 },
            { name: 'not a name', type: 'f32', value: 1 }
        ];
        const project = read(pass('image', 'MainImage', { uniforms, channels: ['London', { id: 'f1', filter: 'mipmap', wrap: 'repeat' }] }))!;
        const [image] = project.passes;
        expect(image.uniforms).toEqual([
            { name: 'iSize', type: 'float', value: [2], min: 0, max: 5, step: 0.1 },
            { name: 'iColor', type: 'color', value: [1, 0.5, 0], min: 0, max: 1 }
        ]);
        expect(image.channels.slice(0, 2)).toEqual([
            { kind: 'texture', asset: 'f1', filter: 'linear', wrap: 'clamp' },
            { kind: 'texture', asset: 'f1', filter: 'mipmap', wrap: 'repeat' }
        ]);
        expect(parseProject(JSON.parse(JSON.stringify(project)))).toEqual(project);
    });

    it('adapts its directives to GLSL, and leaves WGSL alone', () => {
        const codeLines = ['#define NOISE', '#define OTHER', '#if NOISE  ', '#elseif 1', '#endif'];
        const code = (language: 'wgsl' | 'glsl') => readV1({ passes: [pass('image', 'MainImage', { codeLines })] }, { ...info, language }, assets)!.passes[0].code;
        expect(code('glsl').split('\n')).toEqual(['#define NOISE 0', '#define OTHER', '#if NOISE  ', '#elif 1', '#endif', '']);
        expect(code('wgsl')).toContain('#define NOISE\n');
    });

    it('rejects files that are not shaders', () => {
        for (const file of [null, 'text', {}, { passes: [] }, { passes: [null, { type: 'other' }] }, { passes: [pass('common', 'Common')] }]) expect(readV1(file, info, assets)).toBeNull();
    });
});

it('decodes the short ids of old links', () => {
    const encode = (hex: string) => {
        let value = BigInt(`0x${hex}`);
        let text = '';
        for (; value > 0n; value /= 62n) text = '0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ'[Number(value % 62n)] + text;
        return text;
    };
    expect(decodeV1Id(encode('68b8931090e336e8a1ad'))).toBe('68b8931090e336e8a1ad');
    expect(decodeV1Id('not-one')).toBeNull();
});
