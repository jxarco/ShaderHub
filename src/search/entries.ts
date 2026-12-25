import type { LucideIcon } from 'lucide-react';
import type { CommunityShader } from '@/data/community';
import { profilePath, type Profile } from '@/data/profiles';
import type { Section } from '@/docs/contents';
import { COMMUNITY } from '@/docs/guide-community';
import { IMPORTING } from '@/docs/guide-import';
import { INPUTS } from '@/docs/guide-inputs';
import { PASSES } from '@/docs/guide-passes';
import { START } from '@/docs/guide-start';
import { TOOLS } from '@/docs/guide-tools';
import type { Project } from '@/format/project';
import { plainText } from '@/format/rich-text';
import { LESSONS, lessonPath } from '@/lessons';
import { snippetPicture } from '@/snippets/pictures';
import { SNIPPETS } from '@/snippets/snippets';
import { searchIn, type Found, type Searchable } from './search';

/** Everything that can be found, and where it leads. */

export const GROUPS = { own: 'Your shaders', shaders: 'Shaders', lessons: 'Lessons', docs: 'Docs', snippets: 'Snippets', people: 'People', pages: 'Go to' } as const;
export type Group = keyof typeof GROUPS;

export interface Entry extends Searchable {
    /** Unique in its group. */
    id: string;
    /** Next to the title. */
    detail?: string;
    /** At the end: its language, or that it is not public. */
    badge?: string;
    /** The address of a page, or something to do. */
    to: string | (() => void);
    /** Instead of the one of its group. */
    Icon?: LucideIcon;
    /** Null when it could have one and does not. */
    picture?: string | null;
    /** For people, who have a round picture, or their initials. */
    avatar?: string | null;
}

export type Entries = Record<Group, Entry[]>;

export const lessonEntries = (): Entry[] => [
    ...LESSONS.map((lesson) => ({ id: lesson.slug, title: lesson.title, detail: lesson.level, text: `${lesson.summary} ${lesson.goals.join(' ')}`, to: lessonPath(lesson), picture: lesson.images.at(-1) })),
    // The parts that explain no term, such as the exercises, have names that say nothing out of their lesson
    ...LESSONS.flatMap((lesson) => {
        const parts = lesson.parts.filter(({ terms }) => terms);
        const place = (id: string) => `${lessonPath(lesson)}#${id}`;
        return [
            ...parts.map(({ id, title }) => ({ id: place(id), title, detail: lesson.title, to: place(id) })),
            ...parts.flatMap(({ id, title, terms }) => terms!.map((term) => ({ id: `${place(id)} ${term}`, title: term, detail: `${title}, in ${lesson.title}`, to: place(id) })))
        ];
    })
];

const GUIDE: Section[] = [START, PASSES, INPUTS, TOOLS, IMPORTING, COMMUNITY];

export const docsEntries = (): Entry[] =>
    GUIDE.flatMap((section) => section.chapters.map(({ id, title, keywords, soon }) => ({ id, title, keywords, detail: section.title ?? undefined, badge: soon ? 'Soon' : undefined, to: `/docs#${id}` })));

export const snippetEntries = (): Entry[] =>
    SNIPPETS.map(({ id, name, category, description, functions, keywords }) => ({
        id,
        title: name,
        detail: functions.join(', '),
        keywords: `${functions.join(' ')} ${keywords ?? ''}`,
        text: `${category} ${description}`,
        to: `/snippets?open=${id}`,
        picture: snippetPicture(id)
    }));

const shaderEntry = ({ id, name, author, tags, description, language, picture }: CommunityShader): Entry => ({
    id,
    title: name,
    detail: author.name,
    keywords: [author.name, author.handle, ...tags].join(' '),
    text: plainText(description),
    badge: language.toUpperCase(),
    to: `/shader/${id}`,
    picture
});

/** The ones of this browser first: they are what someone was doing. A draft of a shader of the account is the same shader. */
export function ownEntries(projects: Project[], own: CommunityShader[], thumbnail: (id: string) => string | null): Entry[] {
    const local = new Set(projects.map(({ id }) => id));
    return [
        ...projects.map(({ id, name, language, base }) => ({ id, title: name || 'Untitled shader', detail: base ? 'Unsaved changes' : 'Only on this device', badge: language.toUpperCase(), to: `/shader/${id}`, picture: thumbnail(id) })),
        ...own.filter(({ id }) => !local.has(id)).map((shader) => ({ ...shaderEntry(shader), detail: shader.isPublic ? 'Public' : 'Private' }))
    ];
}

/** The most liked first, for the ones that match as well as each other. */
export const shaderEntries = (shaders: CommunityShader[], own: Entry[]): Entry[] => {
    const ids = new Set(own.map(({ id }) => id));
    return shaders.filter(({ id }) => !ids.has(id)).sort((a, b) => b.likes - a.likes).map(shaderEntry);
};

export const peopleEntries = (profiles: Profile[]): Entry[] =>
    profiles.filter(({ isPublic, handle }) => isPublic && handle).map(({ id, name, handle, bio, avatar }) => ({ id, title: name, detail: `@${handle}`, keywords: handle, text: plainText(bio), to: profilePath(handle), avatar }));

export interface Results {
    group: Group;
    found: Entry[];
    /** How many there are, with the ones that do not fit. */
    total: number;
}

const MOST = 5;

/** What is yours is what you are looking for, unless something else has exactly that name. */
const order = ({ group, found }: { group: Group; found: Found<Entry>[] }) => found[0].rank - (group === 'own' ? 1 : 0);

/** Searches in every group. The one with the best result goes first. */
export function searchAll(entries: Partial<Entries>): (query: string) => Results[] {
    const groups = (Object.keys(GROUPS) as Group[]).flatMap((group) => (entries[group] ? [{ group, search: searchIn(entries[group]) }] : []));
    return (query) =>
        groups
            .map(({ group, search }): { group: Group; found: Found<Entry>[] } => ({ group, found: search(query) }))
            .filter(({ found }) => found.length)
            .sort((a, b) => order(a) - order(b))
            .map(({ group, found }) => ({ group, found: found.slice(0, MOST).map(({ item }) => item), total: found.length }));
}
