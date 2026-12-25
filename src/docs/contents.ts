import type { ComponentType } from 'react';

export interface Chapter {
    /** Unique in its page: also the part of the address after #. */
    id: string;
    title: string;
    /** Other words that people look for: the names it explains, and other ways to say them. */
    keywords?: string;
    /** Something this version does not have yet. */
    soon?: boolean;
    Body: ComponentType;
}

/** A group of chapters, which opens and closes in the index. Without a title, its chapters are a plain list, with a line before the next one. */
export interface Section {
    id: string;
    title: string | null;
    chapters: Chapter[];
}

export const sectionOf = (sections: Section[], chapterId: string | null) => sections.find(({ chapters }) => chapters.some(({ id }) => id === chapterId)) ?? null;

/** How far from the top of the window a chapter starts to be the one you are reading. */
const READING_LINE = 140;

/**
 * Which chapter someone is reading: the last one to cross a line near the top of the window.
 * The last chapters could never reach it, so the line goes down over the last screen of the page.
 */
export function readingChapter(tops: { id: string; top: number }[], windowHeight: number, remaining: number): string | null {
    const nearEnd = Math.min(1, Math.max(0, 1 - remaining / windowHeight));
    const line = READING_LINE + (windowHeight - READING_LINE) * nearEnd;
    return (tops.findLast(({ top }) => top <= line) ?? tops[0])?.id ?? null;
}
