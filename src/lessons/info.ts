import type { ComponentType } from 'react';

/** From the first pixels to what engines do. */
export type Level = 'Basics' | 'Surfaces' | 'Effects' | 'Scenes' | 'Pro';

export interface LessonBlock {
    /** Its place in the page. */
    id: string;
    level: Level;
    text: string;
}

/** What the lists need to know about a lesson. Its page loads apart, because lessons are long. */
export interface LessonInfo {
    slug: string;
    title: string;
    summary: string;
    /** The block where it is. */
    level: Level;
    /** Four pictures of what you see in it. The last one is also its cover. */
    images: string[];
    /** What you can do after it. */
    goals: string[];
    /** It is all text and figures, so there is no language to choose. */
    withoutCode?: true;
    /** Not in any list nor in the search yet. It still opens with its address. */
    hidden?: true;
    /** Every part, in order. The progress counts them. */
    parts: LessonPart[];
    Page: ComponentType<{ info: LessonInfo }>;
}

export interface LessonPart {
    /** Unique in its lesson, and part of the address after #. */
    id: string;
    title: string;
    /** The technical words that it explains, so they can be searched: every Term of its text, and other names for them. */
    terms?: string[];
}
