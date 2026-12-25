import { describe, expect, it } from 'vitest';
import type { CommunityShader } from './community';
import { countTags, filterShaders, readFilters, writeFilters } from './explore';

const shader = (id: string, changes: Partial<CommunityShader> = {}): CommunityShader => ({
    id,
    name: id,
    description: '',
    author: { id: 'ana', name: 'Ana', handle: 'ana_cg' },
    language: 'wgsl',
    tags: [],
    likes: 0,
    views: 0,
    createdAt: '2026-01-01',
    picture: null,
    pictureId: null,
    isPublic: true,
    remixable: true,
    fileId: id,
    ...changes
});
const all = readFilters(new URLSearchParams());
const ids = (shaders: CommunityShader[]) => shaders.map(({ id }) => id);

const shaders = [
    shader('waves', { tags: ['cg'], likes: 1, views: 9, createdAt: '2026-01-02' }),
    shader('glass', { description: 'Refraction', language: 'glsl', likes: 4, createdAt: '2026-01-01' }),
    shader('fire', { author: { id: 'leo', name: 'Leo', handle: null }, tags: ['cg', 'sdf'], likes: 1, views: 20, createdAt: '2026-01-03' })
];

describe('filterShaders', () => {
    it('sorts by date, likes and views', () => {
        expect(ids(filterShaders(shaders, all))).toEqual(['fire', 'waves', 'glass']);
        expect(ids(filterShaders(shaders, { ...all, sort: 'likes' }))).toEqual(['glass', 'fire', 'waves']);
        expect(ids(filterShaders(shaders, { ...all, sort: 'views' }))).toEqual(['fire', 'waves', 'glass']);
    });

    it('searches names, descriptions, authors and tags, and needs every word', () => {
        expect(ids(filterShaders(shaders, { ...all, search: 'refraction' }))).toEqual(['glass']);
        expect(ids(filterShaders(shaders, { ...all, search: 'ana_cg' }))).toEqual(['waves', 'glass']);
        expect(ids(filterShaders(shaders, { ...all, search: ' LEO  sdf ' }))).toEqual(['fire']);
        expect(ids(filterShaders(shaders, { ...all, search: 'leo waves' }))).toEqual([]);
    });

    it('combines language, tag and search', () => {
        expect(ids(filterShaders(shaders, { ...all, language: 'glsl' }))).toEqual(['glass']);
        expect(ids(filterShaders(shaders, { ...all, tag: 'cg', search: 'ana' }))).toEqual(['waves']);
    });
});

describe('filters in the address', () => {
    it('survive a round trip, and ignore values that do not exist', () => {
        const filters = { search: 'a b', language: 'glsl', tag: 'sdf', sort: 'likes' } as const;
        expect(readFilters(writeFilters(filters))).toEqual(filters);
        expect(writeFilters(all).size).toBe(0);
        expect(readFilters(new URLSearchParams('language=hlsl&sort=toString'))).toEqual(all);
    });
});

it('counts tags, most used first', () => {
    expect(countTags(shaders)).toEqual([['cg', 2], ['sdf', 1]]);
});
