import { describe, expect, it } from 'vitest';
import type { Language, Project } from '@/format/project';
import { createPass, createProject } from '@/format/templates';
import { createInspection, expressionAt, inspectableNames, maskComments } from './inspect';

/** "|" marks the cursor, or both ends of the selection. */
function parse(marked: string) {
    const from = marked.indexOf('|');
    const last = marked.lastIndexOf('|');
    return { code: marked.replaceAll('|', ''), range: { from, to: last === from ? from : last - 1 } };
}

function find(marked: string) {
    const { code, range } = parse(marked);
    const found = expressionAt(code, range);
    return found && code.slice(found.from, found.to);
}

function record(marked: string, language: Language = 'wgsl') {
    const { code, range } = parse(marked);
    const project: Project = createProject('fullscreen', language);
    project.passes[0].code = code;
    const found = expressionAt(code, range);
    const request = found && createInspection(project, { ...found, passId: project.passes[0].id });
    return request?.variants.map((variant) => variant('REC').pass.code.replace(/\s+/g, ' ')) ?? null;
}

describe('expressionAt', () => {
    it('takes the name under the cursor, up to the field it is on', () => {
        expect(find('fn f() { let a = u|v.x; }')).toBe('uv');
        expect(find('fn f() { let a = uv.|x; }')).toBe('uv.x');
        expect(find('fn f() { let a = in.nor|mal; }')).toBe('in.normal');
        expect(find('fn f() { let a = i|n.normal; }')).toBe('in');
        expect(find('fn f() { let normal| = b; }')).toBe('normal');
    });

    it('ignores calls, types, keywords, numbers, comments and code outside functions', () => {
        for (const code of ['fn f() { let a = norma|lize(b); }', 'fn f() { let a : vec3|f = b; }', 'fn f() { le|t a = b; }', 'fn f() { let a = 1|2.0; }', 'fn f() { let a = textureSample(iChan|nel0, bilinearSampler, uv); }', 'fn f() { /* u|v */ }', 'const P|I = 3.0;', 'fn f|() {}']) {
            expect(find(code), code).toBeNull();
        }
    });

    it('takes a selection as it is, without the spaces around it', () => {
        expect(find('fn f() { let a =| b * 0.5 + 0.5 |; }')).toBe('b * 0.5 + 0.5');
    });

    it('offers the same names it can find', () => {
        const code = 'fn mainImage(uv : vec2f) -> vec4f { let c = sin(uv.x) * iTime; return vec4f(c); }';
        expect(inspectableNames(code).map(({ from, to }) => code.slice(from, to))).toEqual(['uv', 'c', 'uv.x', 'iTime', 'c']);
    });
});

describe('where the value is recorded', () => {
    it('after the statement that sets it', () => {
        expect(record('fn f() { let a| = b; g(); }')?.[0]).toBe('fn f() { let a = b; REC(a); g(); }');
        expect(record('fn f() { var a| : f32 = b; g(); }')?.[0]).toBe('fn f() { var a : f32 = b; REC(a); g(); }');
        expect(record('fn f() { a| += b; g(); }')?.[0]).toBe('fn f() { a += b; REC(a); g(); }');
        expect(record('fn f() { u|v.x = b; g(); }')?.[0]).toBe('fn f() { uv.x = b; REC(uv); g(); }');
        expect(record('void f() { vec3 a|; g(); }', 'glsl')?.[0]).toBe('void f() { vec3 a; REC(a); g(); }');
    });

    it('before the statement that uses it', () => {
        expect(record('fn f() { g(); a = a| + 1.0; }')?.[0]).toBe('fn f() { g(); REC(a); a = a + 1.0; }');
        expect(record('fn f() { g(); return a|; }')?.[0]).toBe('fn f() { g(); REC(a); return a; }');
        expect(record('fn f() { if (a| == b) { g(); } }')?.[0]).toBe('fn f() { REC(a); if (a == b) { g(); } }');
    });

    it('inside a loop for its counter, and inside the body for a parameter', () => {
        expect(record('fn f() { for (var i| = 0; i < 4; i++) { g(); } }')?.[0]).toBe('fn f() { for (var i = 0; i < 4; i++) { REC(i); g(); } }');
        expect(record('fn f(a| : f32) { g(); }')?.[0]).toBe('fn f(a : f32) { REC(a); g(); }');
    });

    it('offers the other side when the first does not compile', () => {
        expect(record('fn f() { if (x) { } else if (a|) { g(); } }')).toContain('fn f() { if (x) { } else if (a) { REC(a); g(); } }');
    });

    it('after a switch label, never before it', () => {
        expect(record('void f() { switch (x) { case 1: g(a|); break; } }', 'glsl')?.[0]).toBe('void f() { switch (x) { case 1: REC(a); g(a); break; } }');
    });

    it('is not fooled by comments', () => {
        expect(record('fn f() { g(); // ; { }\n let b = a|; }')?.[0]).toBe('fn f() { g(); REC(a); // ; { } let b = a; }');
        expect(maskComments('a // b\nc /* d\ne */ f')).toBe('a     \nc     \n     f');
    });

    it('keeps every line in its place', () => {
        const { code, range } = parse('fn f() {\n    let a| = b;\n    g();\n}');
        const project = createProject('fullscreen', 'wgsl');
        project.passes[0].code = code;
        const request = createInspection(project, { ...expressionAt(code, range)!, passId: project.passes[0].id })!;
        for (const variant of request.variants) expect(variant('REC').pass.code.split('\n')).toHaveLength(4);
    });
});

describe('createInspection', () => {
    it('knows which stage runs the code', () => {
        const project = createProject('mesh', 'wgsl');
        const [mesh] = project.passes;
        const at = (text: string) => ({ passId: mesh.id, from: mesh.code.indexOf(text), to: mesh.code.indexOf(text) + text.length });
        expect(createInspection(project, at('out.worldPos'))?.stage).toBe('vertex');
        expect(createInspection(project, at('normalize(in.normal)'))?.stage).toBe('fragment');
    });

    it('runs Common code in the last pass that calls it', () => {
        const project = createProject('post', 'wgsl');
        const [common, mesh, image] = project.passes;
        common.code = 'fn shade(x : f32) -> f32 { return x * 2.0; }';
        const target = { passId: common.id, from: common.code.indexOf('x * 2.0'), to: common.code.indexOf('x * 2.0') + 7 };
        expect(createInspection(project, target)?.passId).toBe(image.id);
        mesh.code += '\nfn other() -> f32 { return shade(1.0); }';
        const request = createInspection(project, target)!;
        expect(request.passId).toBe(mesh.id);
        expect(request.variants[0]('REC').common?.code).toContain('REC(x * 2.0);');
        expect(request.variants[0]('REC').pass.code).toBe(mesh.code);
    });

    it('rejects code outside functions and stale ranges', () => {
        const project = createProject('fullscreen', 'wgsl');
        project.passes[0] = { ...createPass('image', 'Image', 'wgsl'), code: 'const A = 1.0;' };
        const passId = project.passes[0].id;
        expect(createInspection(project, { passId, from: 6, to: 7 })).toBeNull();
        expect(createInspection(project, { passId, from: 90, to: 99 })).toBeNull();
        expect(createInspection(project, { passId: 'gone', from: 0, to: 1 })).toBeNull();
    });
});
