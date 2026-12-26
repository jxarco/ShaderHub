import { describe, expect, it } from 'vitest';
import { addPass, canAddPass, hasCamera, nextPassName, outputPass, parseProject, removePass, restorePass, sameContent, updatePass } from './project';
import { createPass, createProject, TEMPLATES, type TemplateId } from './templates';

const types = (project: { passes: { type: string }[] }) => project.passes.map((pass) => pass.type);

describe('templates', () => {
    it.each(Object.keys(TEMPLATES) as TemplateId[])('%s survives a save and a load in both languages', (template) => {
        for (const language of ['wgsl', 'glsl'] as const) {
            const project = createProject(template, language);
            expect(parseProject(JSON.parse(JSON.stringify(project)))).toEqual(project);
        }
    });
});

describe('parseProject', () => {
    it('keeps where a copy comes from, and drops it when it is incomplete', () => {
        const project = createProject('mesh', 'glsl');
        const origin = { id: 'a', name: 'Waves', author: 'Ana' };
        expect(parseProject({ ...project, origin })).toEqual({ ...project, origin });
        expect(parseProject({ ...project, origin: { id: 'a' } })).toEqual(project);
    });

    it('keeps the aspect when it knows it, and reads how 16:9 was saved before', () => {
        const project = createProject('mesh', 'glsl');
        expect(parseProject({ ...project, aspect: 'tall' })).toEqual({ ...project, aspect: 'tall' });
        expect(parseProject({ ...project, aspect: 'toString' })).toEqual(project);
        expect(parseProject({ ...project, wide: true })).toEqual({ ...project, aspect: 'wide' });
    });
});

describe('sameContent', () => {
    it('ignores ids and dates, but not code, names or channels', () => {
        const project = createProject('post', 'wgsl', 'Candy torus');
        const mesh = project.passes[1];
        expect(sameContent(project, { ...createProject('post', 'wgsl', 'Candy torus'), updatedAt: 0 })).toBe(true);
        expect(sameContent(project, createProject('post', 'glsl', 'Candy torus'))).toBe(false);
        expect(sameContent(project, { ...project, name: 'Mine' })).toBe(false);
        expect(sameContent(project, { ...project, aspect: 'square' })).toBe(false);
        expect(sameContent(project, updatePass(project, mesh.id, { code: `${mesh.code} ` }))).toBe(false);
        expect(sameContent(project, updatePass(project, project.passes[2].id, { channels: mesh.channels }))).toBe(false);
    });
});

describe('passes', () => {
    it('keeps Common first and Image last', () => {
        let project = createProject('fullscreen', 'wgsl');
        project = addPass(project, createPass('buffer', 'Buffer', 'wgsl'));
        project = addPass(project, createPass('common', 'Common', 'wgsl'));
        project = addPass(project, createPass('mesh', 'Mesh', 'wgsl'));
        expect(types(project)).toEqual(['common', 'buffer', 'mesh', 'image']);
        expect(outputPass(project)?.type).toBe('image');
        expect(hasCamera(project)).toBe(true);
    });

    it('allows one Common and one Image, and any number of buffers', () => {
        const project = createProject('post', 'wgsl');
        expect(canAddPass(project, 'image')).toBe(false);
        expect(canAddPass(project, 'common')).toBe(false);
        expect(canAddPass(project, 'mesh')).toBe(true);
        expect(nextPassName(project, 'mesh')).toBe('Mesh 2');
        expect(nextPassName(project, 'buffer')).toBe('Buffer');
    });

    it('disconnects a removed pass, and restores it with its connections', () => {
        const before = createProject('post', 'wgsl');
        const mesh = before.passes[1];
        const removed = removePass(before, mesh.id);
        expect(removed.passes.at(-1)?.channels[0]).toBeNull();
        expect(restorePass(removed, before, mesh.id)).toEqual(before);
    });

    it('restores one pass without undoing later changes', () => {
        const before = createProject('post', 'wgsl');
        const [common, mesh, image] = before.passes;
        let project = removePass(before, mesh.id);
        project = removePass(project, common.id);
        project = updatePass(project, image.id, { code: 'edited' });
        project = restorePass(project, before, mesh.id);
        expect(types(project)).toEqual(['mesh', 'image']);
        expect(project.passes[1].code).toBe('edited');
        expect(project.passes[1].channels[0]).toEqual({ kind: 'pass', passId: mesh.id });
    });
});

describe('parseProject', () => {
    it.each([null, 'text', {}, { version: 1 }, { version: 2, id: 'a', language: 'hlsl', passes: [] }, { version: 2, id: 'a', language: 'wgsl', passes: [] }])('rejects %j', (value) => {
        expect(parseProject(value)).toBeNull();
    });

    it('repairs channels and models it does not know', () => {
        const parsed = parseProject({ version: 2, id: 'a', language: 'wgsl', passes: [{ id: 'm', type: 'mesh', code: '', model: 'teapot', channels: [{ kind: 'video' }] }] });
        expect(parsed?.passes[0]).toMatchObject({ model: 'torus', channels: [null, null, null, null] });
    });
});
