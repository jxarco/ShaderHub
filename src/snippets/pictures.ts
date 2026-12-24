const PICTURES = import.meta.glob<string>('./pictures/*.webp', { eager: true, query: '?url&no-inline', import: 'default' });

/** What the demo of a card looks like, for when it is not running. */
export const snippetPicture = (id: string): string | null => PICTURES[`./pictures/${id}.webp`] ?? null;
