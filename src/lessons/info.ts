import type { ComponentType } from 'react';

/** What the lists need to know about a lesson. Its page loads apart, because lessons are long. */
export interface LessonInfo {
    slug: string;
    title: string;
    summary: string;
    /** From the first pixels to what engines do. */
    level: 'Basics' | 'Surfaces' | 'Effects' | 'Scenes' | 'Pro';
    /** Four pictures of what you see in it. */
    images: string[];
    /** What you can do after it. */
    goals: string[];
    /** It is all text and figures, so there is no language to choose. */
    withoutCode?: true;
    /** Every part, in order. The progress counts them. */
    parts: LessonPart[];
    Page: ComponentType<{ info: LessonInfo }>;
}

export interface LessonPart {
    /** Unique in its lesson, and part of the address after #. */
    id: string;
    title: string;
}
