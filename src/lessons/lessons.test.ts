import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { statementsIn } from '@/engine/trace';
import { ALL_LESSONS, BLOCKS, LESSONS, lessonPath } from '.';
import { readNumber, writeNumber } from './book/numbers';
import * as firstShader from './first-shader/code';
import * as normals from './normals-to-light/code';
import * as textures from './textures/code';
import * as stripes from './uvs-to-stripes/code';

describe('the list of lessons', () => {
    it('has ids that do not repeat', () => {
        expect(new Set(ALL_LESSONS.map(({ slug }) => slug)).size).toBe(ALL_LESSONS.length);
        for (const { parts } of ALL_LESSONS) expect(new Set(parts.map(({ id }) => id)).size).toBe(parts.length);
    });

    it('goes from one block to the next', () => {
        const order = ALL_LESSONS.map(({ level }) => BLOCKS.findIndex((block) => block.level === level));
        expect(order).toEqual(order.toSorted((a, b) => a - b));
    });

    it('is in the sitemap', () => {
        const pages = [...readFileSync('public/sitemap.xml', 'utf8').matchAll(/<loc>https:\/\/shaderhub\.dev(.+)<\/loc>/g)].map(([, path]) => path);
        expect(pages.filter((path) => path.startsWith('/learn/'))).toEqual(LESSONS.map(lessonPath));
    });

    it.each(LESSONS)('has no link from $slug to a lesson that is hidden or gone', ({ slug }) => {
        const links = [...readFileSync(`src/lessons/${slug}/index.tsx`, 'utf8').matchAll(/"(\/learn\/[\w-]+)/g)].map(([, path]) => path);
        expect(LESSONS.map(lessonPath)).toEqual(expect.arrayContaining(links));
    });
});

describe('the numbers of a line', () => {
    const wgsl = 'let light  = normalize(vec3f(0.8, 0.5, -0.4));\nlet ambient = 0.08;';

    it('are read without the ones of a type', () => {
        expect([0, 1, 2, 3].map((i) => readNumber(wgsl, 'light', i))).toEqual([0.8, 0.5, -0.4, null]);
        expect(readNumber('vec3 light = vec3(1.0, 2, .5);', 'light', 2)).toBe(0.5);
        expect(readNumber(wgsl, 'albedo', 0)).toBeNull();
    });

    it('are written in their place', () => {
        const edit = writeNumber(wgsl, 'light', 2, 0.25, 0.01)!;
        expect(wgsl.slice(0, edit.from) + edit.insert + wgsl.slice(edit.to)).toContain('vec3f(0.8, 0.5, 0.25)');
        expect(writeNumber(wgsl, 'ambient', 0, -0.0001, 0.01)!.insert).toBe('0.00');
        expect(writeNumber(wgsl, 'ambient', 0, 3, 1)!.insert).toBe('3.0');
        expect(writeNumber(wgsl, 'missing', 0, 1, 0.01)).toBeNull();
    });
});

describe('what each line gives', () => {
    const names = (source: string) => statementsIn(source).map(({ line, from, to }) => [line, source.slice(from, to)]);

    it('finds what a line sets or returns', () => {
        expect(names('fn f(a : f32) -> f32 {\n    let b : f32 = a * 2.0; // twice\n    var c = b;\n    c += 1.0;\n    if (c == b) { return 0.0; }\n    return c + b;\n}')).toEqual([[2, 'b'], [3, 'c'], [4, 'c'], [6, 'c + b']]);
        expect(names('vec4 f() {\n    vec3  n = vec3(1.0);\n    n.x = 0.0;\n    return vec4(n, 1.0);\n}')).toEqual([[2, 'n'], [3, 'n'], [4, 'vec4(n, 1.0)']]);
    });

    /** Whole shaders of a figure, which nobody reads next to each other. */
    const apart = ['CANDY', 'OLD_PAINT', 'PLANET'];
    const sources = Object.entries({ firstShader, stripes, textures, normals }).flatMap(([lesson, code]) => Object.entries(code).flatMap(([name, value]) => (!apart.includes(name) && value && typeof value === 'object' && 'glsl' in value ? [{ name: `${lesson}.${name}`, ...value }] : [])));

    it.each(sources)('is the same in both languages of $name', ({ wgsl, glsl }) => {
        const [inWgsl, inGlsl] = [wgsl, glsl].map((source) => names(source).map(([line, name]) => `${line} ${String(name).replace(/vec(\d)f/g, 'vec$1')}`));
        expect(inWgsl).toEqual(inGlsl);
    });
});
