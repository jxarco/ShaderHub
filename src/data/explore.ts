import { LANGUAGES, type Language } from '@/format/project';
import { plainText } from '@/format/rich-text';
import type { CommunityShader } from './community';

export const SORTS = { newest: 'Newest', likes: 'Most liked', views: 'Most viewed' } as const;
export type Sort = keyof typeof SORTS;

export interface Filters {
    search: string;
    language: Language | null;
    tag: string | null;
    sort: Sort;
}

export function readSort(params: URLSearchParams): Sort {
    const sort = params.get('sort') ?? '';
    return Object.hasOwn(SORTS, sort) ? (sort as Sort) : 'newest';
}

/** The filters live in the address, so a search can be shared and the back button works. */
export function readFilters(params: URLSearchParams): Filters {
    return {
        search: params.get('q') ?? '',
        language: LANGUAGES.find((language) => language === params.get('language')) ?? null,
        tag: params.get('tag'),
        sort: readSort(params)
    };
}

export function writeFilters({ search, language, tag, sort }: Filters): URLSearchParams {
    const params = new URLSearchParams();
    if (search) params.set('q', search);
    if (language) params.set('language', language);
    if (tag) params.set('tag', tag);
    if (sort !== 'newest') params.set('sort', sort);
    return params;
}

const ORDER: Record<Sort, (a: CommunityShader, b: CommunityShader) => number> = {
    newest: (a, b) => b.createdAt.localeCompare(a.createdAt),
    likes: (a, b) => b.likes - a.likes || b.views - a.views,
    views: (a, b) => b.views - a.views
};

export function sortShaders(shaders: CommunityShader[], sort: Sort): CommunityShader[] {
    return [...shaders].sort(ORDER[sort]);
}

export function filterShaders(shaders: CommunityShader[], { search, language, tag, sort }: Filters): CommunityShader[] {
    const words = search.toLowerCase().split(/\s+/).filter(Boolean);
    const found = shaders.filter((shader) => {
        if (language && shader.language !== language) return false;
        if (tag && !shader.tags.includes(tag)) return false;
        const text = [shader.name, plainText(shader.description), shader.author.name, shader.author.handle, ...shader.tags].join(' ').toLowerCase();
        return words.every((word) => text.includes(word));
    });
    return sortShaders(found, sort);
}

/** Every tag with how many shaders use it, most used first. */
export function countTags(shaders: CommunityShader[]): [tag: string, count: number][] {
    const counts = new Map<string, number>();
    for (const tag of shaders.flatMap((shader) => [...new Set(shader.tags)])) counts.set(tag, (counts.get(tag) ?? 0) + 1);
    return [...counts].sort(([a, countA], [b, countB]) => countB - countA || a.localeCompare(b));
}
