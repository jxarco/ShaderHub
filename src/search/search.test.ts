import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import type { CommunityShader } from '@/data/community';
import type { Profile } from '@/data/profiles';
import { UNIFORMS } from '@/editor/vocabulary';
import { createProject } from '@/format/templates';
import { ALL_LESSONS } from '@/lessons';
import { docsEntries, lessonEntries, ownEntries, peopleEntries, searchAll, shaderEntries, snippetEntries } from './entries';
import { searchIn } from './search';

const titles = (items: { title: string; keywords?: string; text?: string }[], query: string) => searchIn(items)(query).map(({ item }) => item.title);

describe('searching', () => {
    it('goes from the title to the text', () => {
        const items = [
            { title: 'Clouds', text: 'made of noise' },
            { title: 'Denoise' },
            { title: 'Fire', keywords: 'noise' },
            { title: 'Value noise' },
            { title: 'Noise and more' },
            { title: 'Noise' }
        ];
        expect(titles(items, 'noise')).toEqual(['Noise', 'Noise and more', 'Value noise', 'Denoise', 'Fire', 'Clouds']);
    });

    it('needs every word, in any order and place', () => {
        const items = [{ title: 'Ocean waves', keywords: 'Ana' }, { title: 'Ocean' }];
        expect(titles(items, 'ana ocean')).toEqual(['Ocean waves']);
        expect(titles(items, 'ocean sky')).toEqual([]);
    });

    it('ignores capitals, accents, apostrophes and hyphens', () => {
        const items = [{ title: 'Z-fighting' }, { title: 'Aida Martínez' }, { title: 'Lambert’s cosine law' }, { title: 'antialiasing' }];
        for (const query of ['z-fighting', 'z fighting', 'ZFighting']) expect(titles(items, query)).toEqual(['Z-fighting']);
        expect(titles(items, 'martinez')).toEqual(['Aida Martínez']);
        expect(titles(items, "lambert's")).toEqual(['Lambert’s cosine law']);
        expect(titles(items, 'anti-aliasing')).toEqual(['antialiasing']);
    });

    it('does not look for one or two letters inside of a word', () => {
        const items = [{ title: 'Plasma' }, { title: 'Smoke' }];
        expect(titles(items, 'sm')).toEqual(['Smoke']);
        expect(titles(items, 'asm')).toEqual(['Plasma']);
    });

    it('finds nothing without a letter or a number', () => {
        for (const query of ['', '  ', '-', '#']) expect(titles([{ title: 'a - # b' }], query)).toEqual([]);
    });
});

const lessons = searchAll({ lessons: lessonEntries() });
const docs = searchAll({ docs: docsEntries() });
const first = (search: typeof docs, query: string) => search(query)[0]?.found[0]?.to;

describe('the lessons', () => {
    it.each(ALL_LESSONS.filter(({ parts }) => parts.some(({ terms }) => terms)))('have every term of $slug', ({ slug, parts }) => {
        const source = readFileSync(`src/lessons/${slug}/index.tsx`, 'utf8');
        const bodies = new Map([...source.matchAll(/^function (\w+)\(.*?\n([\s\S]*?)^}/gm)].map(([, name, body]) => [name, body]));
        for (const { id, terms = [] } of parts) {
            const name = new RegExp(`^    ${id}: \\{ Body: (\\w+)`, 'm').exec(source)![1];
            const marked = [...(bodies.get(name) ?? '').matchAll(/<Term>(.*?)<\/Term>/g)].map(([, term]) => term);
            expect(terms, `${slug}#${id}`).toEqual(expect.arrayContaining(marked));
        }
    });

    it('are found by what they explain', () => {
        expect(first(lessons, 'z-fighting')).toBe('/learn/triangle-to-pixel#depth');
        expect(first(lessons, 'cross product')).toBe('/learn/vectors#cross');
        expect(first(lessons, 'vectors')).toBe('/learn/vectors');
    });
});

describe('the docs', () => {
    it.each([...UNIFORMS, 'iMouse.scroll', '#storage', '#dispatch_once', '#define', 'keyPressed', 'mainVertex', 'mainVolume', 'mainCompute', 'samplerCube', 'bilinearSampler'])('explain %s', (name) => {
        expect(docs(name)[0]?.total).toBeGreaterThan(0);
    });

    it('are found by other names of things', () => {
        expect(first(docs, 'debug')).toBe('/docs#inspecting');
        expect(first(docs, 'audio')).toBe('/docs#sound-and-video');
        expect(first(docs, 'iMouse')).toBe('/docs#mouse');
    });
});

it('has nothing twice in a group', () => {
    for (const entries of [lessonEntries(), docsEntries(), snippetEntries()]) expect(new Set(entries.map(({ id }) => id)).size).toBe(entries.length);
});

describe('the community', () => {
    const shader = (id: string, name: string, more: Partial<CommunityShader> = {}): CommunityShader => ({
        id,
        name,
        description: '',
        author: { id: 'ana', name: 'Ana', handle: 'ana' },
        language: 'wgsl',
        tags: [],
        likes: 0,
        views: 0,
        createdAt: '',
        picture: null,
        pictureId: null,
        isPublic: true,
        remixable: true,
        fileId: '',
        ...more
    });
    const profile = (handle: string, isPublic: boolean): Profile => ({ id: handle, handle, name: handle, bio: '', avatar: null, isPublic });

    it('has each shader once, with what is not saved yet', () => {
        const draft = { ...createProject('fullscreen', 'wgsl'), id: 'one', name: 'Draft', base: 'file' };
        const own = ownEntries([draft], [shader('one', 'Saved'), shader('two', 'Hidden', { isPublic: false })], () => null);
        expect(own.map(({ title, detail }) => [title, detail])).toEqual([
            ['Draft', 'Unsaved changes'],
            ['Hidden', 'Private']
        ]);
        expect(shaderEntries([shader('one', 'Saved'), shader('three', 'Other')], own).map(({ id }) => id)).toEqual(['three']);
    });

    it('starts with the most liked, among the ones that match the same', () => {
        const entries = shaderEntries([shader('a', 'Sea'), shader('b', 'Sea', { likes: 3 })], []);
        expect(searchAll({ shaders: entries })('sea')[0].found.map(({ id }) => id)).toEqual(['b', 'a']);
    });

    it('does not show private profiles', () => {
        expect(peopleEntries([profile('ana', true), profile('ben', false)]).map(({ id }) => id)).toEqual(['ana']);
    });

    it('shows a few of each group, and says how many there are', () => {
        const entries = shaderEntries(Array.from({ length: 9 }, (_, i) => shader(`${i}`, `Sea ${i}`)), []);
        const [{ found, total }] = searchAll({ shaders: entries })('sea');
        expect([found.length, total]).toEqual([5, 9]);
    });

    it('puts the group with the best result first', () => {
        const groups = searchAll({ shaders: shaderEntries([shader('a', 'Deep noise')], []), people: peopleEntries([profile('noise', true)]) })('noise');
        expect(groups.map(({ group }) => group)).toEqual(['people', 'shaders']);
    });

    it('puts yours before the rest, except when another one has that name', () => {
        const own = ownEntries([], [shader('a', 'Secret waves')], () => null);
        const order = (name: string) => searchAll({ own, shaders: shaderEntries([shader('b', name)], own) })('waves').map(({ group }) => group);
        expect(order('Waves and foam')).toEqual(['own', 'shaders']);
        expect(order('Waves')).toEqual(['shaders', 'own']);
    });
});
