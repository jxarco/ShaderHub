import { useCallback, useEffect, useState } from 'react';
import type { Lesson } from './lesson';

const PREFIX = 'shaderhub:lesson:';

interface Progress {
    /** Ids of the finished steps and challenges. */
    done: string[];
    /** Code that the reader changed, by `codeKey`. */
    code: Record<string, string>;
}

function load(slug: string): Progress {
    try {
        const saved: unknown = JSON.parse(localStorage.getItem(PREFIX + slug) ?? '{}');
        const { done, code } = (saved ?? {}) as Partial<Record<keyof Progress, unknown>>;
        return {
            done: Array.isArray(done) ? done.filter((id) => typeof id === 'string') : [],
            code: Object.fromEntries(Object.entries(code ?? {}).filter(([, value]) => typeof value === 'string'))
        };
    } catch {
        return { done: [], code: {} };
    }
}

/** How many steps are finished, counting the challenge as one. */
export function countDone({ slug, steps, challenge }: Lesson): number {
    const { done } = load(slug);
    return [...steps, challenge].filter(({ id }) => done.includes(id)).length;
}

/** What the reader has done in a lesson, saved in this browser. */
export function useProgress(slug: string) {
    const [progress, setProgress] = useState(() => load(slug));

    useEffect(() => {
        try {
            localStorage.setItem(PREFIX + slug, JSON.stringify(progress));
        } catch {
            // The lesson still works, it just starts over next time
        }
    }, [slug, progress]);

    const complete = useCallback((...ids: string[]) => {
        setProgress((current) => {
            const added = ids.filter((id) => !current.done.includes(id));
            return added.length ? { ...current, done: [...current.done, ...added] } : current;
        });
    }, []);

    /** Null goes back to the original code. */
    const setCode = useCallback((key: string, code: string | null) => {
        setProgress((current) => {
            const { [key]: _, ...others } = current.code;
            return { ...current, code: code === null ? others : { ...others, [key]: code } };
        });
    }, []);

    return { done: progress.done, code: progress.code, complete, setCode };
}

export type LessonProgress = ReturnType<typeof useProgress>;
