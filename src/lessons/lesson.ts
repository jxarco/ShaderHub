import type { ReactNode } from 'react';
import { emptyChannels, type Language, type ModelName, type Pass, type Project } from '@/format/project';
import { MESH_VERTEX, type Sources } from '@/format/templates';

/** What the code of a lesson runs on. */
export interface Scene {
    /** Of the lesson. */
    slug: string;
    title: string;
    model: ModelName;
}

/** The first kind of lesson, which is only data: some steps and a challenge. `classic-lesson.tsx` runs them. */
export interface Lesson extends Scene {
    intro: ReactNode;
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

function meshPass(scene: Scene, language: Language, id: string, code: string): Pass {
    return { id, type: 'mesh', name: 'Mesh', code: hiddenCode(language) + code, channels: emptyChannels(), model: scene.model };
}

/** A project whose result is the code of the reader. The others only run to compare with it. */
export function lessonProject(scene: Scene, language: Language, code: string, others: Record<string, string> = {}): Project {
    const passes = Object.entries({ ...others, [READER_PASS]: code }).map(([id, code]) => meshPass(scene, language, id, code));
    return { version: 2, id: scene.slug, name: scene.title, language, passes, updatedAt: 0 };
}
