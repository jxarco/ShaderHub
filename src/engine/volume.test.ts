import { describe, expect, it } from 'vitest';
import { LANGUAGES, parseProject, sameContent, updatePass, type Channel, type Project } from '@/format/project';
import { createPass, createProject } from '@/format/templates';
import { resolveProject } from './declared';
import { createInspection } from './inspect';
import { isStill, placeSlice, readsChannels } from './volume';
import { composeGlsl } from './webgl/source';
import { composeWgsl } from './webgpu/source';

const passesOf = (project: Project) => resolveProject(project).project.passes;

describe('a volume', () => {
    it('fills its voxels in both languages', () => {
        const wgsl = composeWgsl({ ...createPass('volume', 'Volume', 'wgsl'), size: 128 }, undefined);
        expect(wgsl.code).toContain('textureStore(volume_, id, mainVolume(');
        expect(wgsl.entries).toMatchObject([{ groupSize: [4, 4, 4], groups: [32, 32, 32], once: false }]);
        expect(composeGlsl(createPass('volume', 'Volume', 'glsl'), undefined).fragment.code).toContain('#define VOLUME_SIZE 64');
    });

    it('is read as a 3D texture, and the other channels are not', () => {
        const [crystal, image] = passesOf(createProject('voxels', 'wgsl'));
        expect(composeWgsl(crystal, undefined)).toMatchObject({ shapes: ['3d', ...Array<string>(11).fill('2d')] });
        expect(composeWgsl(image, undefined).code).toMatch(/iChannel0 : texture_3d<f32>;[^]*iChannel1 : texture_2d<f32>;/);
        const [, inGlsl] = passesOf(createProject('voxels', 'glsl'));
        expect(composeGlsl(inGlsl, undefined).fragment.code).toMatch(/uniform sampler3D iChannel0;\nuniform sampler2D iChannel1;/);
    });

    it('gives its size as a constant, but only to itself', () => {
        const code = 'const N = VOLUME_SIZE;';
        const volume = { ...createPass('volume', 'Volume', 'wgsl'), code, size: 32 as const };
        expect(composeWgsl(volume, undefined).code).toContain('const N = 32;');
        expect(composeWgsl({ ...volume, type: 'image' }, undefined).code).toContain(code);
    });

    it('is inspected in the pass that fills it', () => {
        for (const language of LANGUAGES) {
            const project = createProject('clouds', language);
            const [noise] = project.passes;
            const from = noise.code.lastIndexOf('noise)');
            const inspection = createInspection(project, { passId: noise.id, from, to: from + 5 });
            expect(inspection).toMatchObject({ passId: noise.id, stage: 'fragment', expression: 'noise' });
        }
    });

    it('explains how to read one when the code declares it', () => {
        const project = createProject('fullscreen', 'glsl');
        const [image] = project.passes;
        const { diagnostics } = resolveProject(updatePass(project, image.id, { code: `uniform sampler3D smoke;\n${image.code}` }));
        expect(diagnostics).toMatchObject([{ passId: image.id, line: 1, message: expect.stringMatching(/through a channel/) }]);
    });
});

describe('a still volume', () => {
    const volume = createPass('volume', 'Volume', 'glsl');

    it('does not depend on anything that changes', () => {
        expect(isStill(volume)).toBe(true);
        expect(isStill({ ...volume, code: `// Without iTime\n${volume.code}` })).toBe(true);
        expect(isStill({ ...volume, code: volume.code.replace('0.5)', '0.5 * iTime)') })).toBe(false);
        expect(isStill(createPass('image', 'Image', 'glsl'))).toBe(false);
    });

    it('is filled again when it reads something, even with the same code', () => {
        expect(readsChannels(volume)).toBe(false);
        expect(readsChannels({ ...volume, channels: [null, { kind: 'keyboard' }, null, null] })).toBe(true);
    });

    it('counts what Common has too', () => {
        const common = (code: string) => ({ ...createPass('common', 'Common', 'wgsl'), code });
        expect(isStill(volume, common('const PI = 3.14;'))).toBe(true);
        expect(isStill(volume, common('fn wave() -> f32 { return sin(iTime); }'))).toBe(false);
        expect(isStill(volume, common('#storage dots array<vec4f, 4>'))).toBe(false);
    });
});

it('puts a slice in the middle of the canvas, without stretching it', () => {
    expect(placeSlice(200, 100, 0.5)).toEqual([2, 1, 0.5]);
    expect(placeSlice(100, 400, 0)).toEqual([1, 4, 0]);
});

describe('the format', () => {
    const read = (pass: object, channel: object) => parseProject({ version: 2, id: 'a', language: 'glsl', passes: [{ id: 'v', type: 'volume', code: '', ...pass }, { id: 'i', type: 'image', code: '', channels: [channel] }] })!;

    it('keeps the size of a volume and how to read it', () => {
        const project = read({ size: 128 }, { kind: 'pass', passId: 'v', filter: 'nearest', wrap: 'repeat' });
        expect(project.passes[0].size).toBe(128);
        expect(project.passes[1].channels[0]).toEqual({ kind: 'pass', passId: 'v', filter: 'nearest', wrap: 'repeat' });
    });

    it('does not trust sizes and filters that do not exist', () => {
        const project = read({ size: 100000 }, { kind: 'pass', passId: 'v', filter: 'mipmap', wrap: 'mirror' });
        expect(project.passes[0].size).toBe(64);
        expect(project.passes[1].channels[0]).toEqual({ kind: 'pass', passId: 'v' });
    });

    it('tells apart two shaders that only read it differently', () => {
        const project = read({}, { kind: 'pass', passId: 'v' });
        const channels: Channel[] = [{ kind: 'pass', passId: 'v', wrap: 'repeat' }, null, null, null];
        expect(sameContent(project, updatePass(project, 'i', { channels }))).toBe(false);
        expect(sameContent(project, updatePass(project, 'v', { size: 32 }))).toBe(false);
        expect(sameContent(project, structuredClone(project))).toBe(true);
    });
});
