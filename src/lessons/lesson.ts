import type { ReactNode } from 'react';
import { emptyChannels, type Language, type ModelName, type Pass, type Project } from '@/format/project';
import { MESH_VERTEX, type Sources } from '@/format/templates';

/** Lessons are data: the text and the code. `lesson-page.tsx` knows how to run any of them. */
export interface Lesson {
    slug: string;
    title: string;
    /** For the list of lessons. */
    summary: string;
    /** Four pictures: the steps and the challenge. */
    images: string[];
    intro: ReactNode;
    model: ModelName;
    steps: LessonStep[];
    challenge: LessonChallenge;
}

/** Only the fragment code. The vertex code is the same everywhere, and readers do not see it. */
export interface LessonStep {
    id: string;
    title: string;
    code: Sources;
    /** Shown under the code. Use `Look` for names that the reader can click to inspect. */
    text: ReactNode;
}

export interface LessonChallenge {
    id: string;
    title: string;
    task: ReactNode;
    start: Sources;
    target: Sources;
    /** From a nudge to the whole solution. The last one is the solution. */
    hints: { text: ReactNode; code?: Sources }[];
    /** Shown once it matches. */
    solved: ReactNode;
}

/** The pass with the code of the reader. */
export const READER_PASS = 'reader';

/** What the engine runs before the code of the reader. */
export const hiddenCode = (language: Language) => MESH_VERTEX[language];

function meshPass(lesson: Lesson, language: Language, id: string, code: string): Pass {
    return { id, type: 'mesh', name: 'Mesh', code: hiddenCode(language) + code, channels: emptyChannels(), model: lesson.model };
}

/** A project whose result is the code of the reader. The others only run to compare with it. */
export function lessonProject(lesson: Lesson, language: Language, code: string, others: Record<string, string> = {}): Project {
    const passes = Object.entries({ ...others, [READER_PASS]: code }).map(([id, code]) => meshPass(lesson, language, id, code));
    return { version: 2, id: lesson.slug, name: lesson.title, language, passes, updatedAt: 0 };
}
