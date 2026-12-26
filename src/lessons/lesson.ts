import type { ReactNode } from 'react';
import { emptyChannels, type Channel, type Language, type ModelName, type Pass, type Project } from '@/format/project';
import { MESH_VERTEX, type Sources } from '@/format/templates';

/** What the code of a lesson runs on. */
export interface Scene {
    /** Of the lesson. */
    slug: string;
    title: string;
    /** Without one, the code fills the whole picture. */
    model?: ModelName;
    /** What it reads through iChannel0 and the next ones. */
    channels?: Channel[];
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

/** What the engine runs before the code of the reader: the vertex function of a model, which is the same everywhere. */
export const hiddenCode = ({ model }: Scene, language: Language) => (model ? MESH_VERTEX[language] : '');

/** The name of what is drawn, for the texts that talk about it. */
export const subjectOf = ({ model }: Scene) => model ?? 'picture';

export function scenePass(scene: Scene, language: Language, id: string, code: string): Pass {
    const { model } = scene;
    const channels = emptyChannels().map((empty, i) => scene.channels?.[i] ?? empty);
    const pass = { id, code: hiddenCode(scene, language) + code, channels };
    if (model) return { ...pass, type: 'mesh', name: 'Mesh', model };
    // There can only be one Image, and it is the one of the reader
    return id === READER_PASS ? { ...pass, type: 'image', name: 'Image' } : { ...pass, type: 'buffer', name: 'Buffer' };
}

/** A project whose result is the code of the reader. The others only run to compare with it. */
export function lessonProject(scene: Scene, language: Language, code: string, others: Record<string, string> = {}): Project {
    const passes = Object.entries({ ...others, [READER_PASS]: code }).map(([id, code]) => scenePass(scene, language, id, code));
    return { version: 2, id: scene.slug, name: scene.title, language, passes, updatedAt: 0 };
}
