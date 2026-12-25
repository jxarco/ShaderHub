import { cleanRichText } from '../format/rich-text.ts';

/** What its author tells about a shader, and how much of it fits. The function of the community uses this too. */
export interface Details {
    name: string;
    /** Rich text. */
    description: string;
    tags: string[];
    isPublic: boolean;
    /** Whether others can save their own version in their account. */
    remixable: boolean;
}

export const NEW_DETAILS: Omit<Details, 'name'> = { description: '', tags: [], isPublic: false, remixable: true };

/** Most shaders are under 30 KB. Something bigger has a picture written inside. */
export const MAX_CODE = 128 * 1024;
export const MAX_PICTURE = 1024 * 1024;
export const MAX_NAME = 64;
export const MAX_TAGS = 5;
const MAX_TAG = 24;
const UNTITLED = 'Untitled shader';

const text = (value: unknown) => (typeof value === 'string' ? value : '');

export const cleanName = (name: unknown) => text(name).trim().slice(0, MAX_NAME) || UNTITLED;

function cleanTags(tags: string[]): string[] {
    const clean = tags.map((tag) => tag.trim().replace(/^#\s*/, '').slice(0, MAX_TAG));
    return [...new Set(clean.filter(Boolean))].slice(0, MAX_TAGS);
}

/** From what someone writes, separated by commas. */
export const readTags = (written: string) => cleanTags(written.split(','));

/** From whatever arrives. What was there before stays as it was, even when it would not fit now: older shaders had other rules. */
export function cleanDetails(value: unknown, before?: Pick<Details, 'description' | 'tags'>): Details {
    const { name, description, tags, isPublic, remixable } = (typeof value === 'object' && value !== null ? value : {}) as Record<string, unknown>;
    const list = Array.isArray(tags) ? tags.filter((tag) => typeof tag === 'string') : [];
    return {
        name: cleanName(name),
        description: before && description === before.description ? before.description : cleanRichText(text(description)),
        tags: before && list.join() === before.tags.join() ? before.tags : cleanTags(list),
        isPublic: isPublic === true,
        remixable: remixable !== false
    };
}
