import { describe, expect, it } from 'vitest';
import { parseProject } from './project';
import { decodeV1Id, readV1, type V1Asset } from './v1';

const info = { id: 'abc', name: 'Old', language: 'wgsl' } as const;
const assets: V1Asset[] = [
    { fileId: 'f1', name: 'London', category: 'texture' },
    { fileId: 'f2', name: 'Song', category: 'sound' }
];
const pass = (type: string, name: string, changes = {}) => ({ type, name, codeLines: ['// a', '// b'], channels: [], uniforms: [], ...changes });
const read = (...passes: unknown[]) => readV1({ passes }, info, assets);

describe('readV1', () => {
    it('gives a project that this version can store', () => {
        const { project, missing } = read(pass('image', 'MainImage'), pass('common', 'Common'))!;
        expect(missing).toEqual([]);
        expect(project.passes.map(({ type, name, code }) => [type, name, code])).toEqual([
            ['common', 'Common', '// a\n// b\n'],
            ['image', 'Image', '// a\n// b\n']
        ]);
        expect(parseProject(JSON.parse(JSON.stringify(project)))).toEqual(project);
    });

    it('connects passes by name, written in either way, and lets a buffer read itself', () => {
        const { project } = read(pass('buffer', 'BufferA', { channels: ['BufferA', null] }), pass('image', 'MainImage', { channels: [null, { id: 'BufferA', category: 'misc' }] }))!;
        const [buffer, image] = project.passes;
        expect(buffer.channels).toEqual([{ kind: 'pass', passId: buffer.id }, null, null, null]);
        expect(image.channels).toEqual([null, { kind: 'pass', passId: buffer.id }, null, null]);
    });

    it('says what is missing, and finds assets by id or by name', () => {
        expect(read(pass('image', 'MainImage', { channels: ['Song', 'Keyboard', 'gone'] }))!.missing).toEqual(['keyboard', 'sound']);
        const compute = read(pass('compute', 'BufferA'), pass('image', 'MainImage', { channels: ['BufferA'] }))!;
        expect(compute.missing).toEqual(['compute']);
        expect(compute.project.passes[0].type).toBe('buffer');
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
