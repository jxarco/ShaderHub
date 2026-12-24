import { useCallback, useEffect, useRef, useState } from 'react';
import { saveProject } from '@/data/local-projects';
import { createId, type Origin, type Project } from '@/format/project';

const SAVE_DELAY = 400;

/**
 * A project that saves itself in this browser shortly after every change.
 * With an origin it belongs to someone else, so the first change turns it into a copy with its own id.
 */
export function useLocalProject(initial: Project, origin?: Origin) {
    const [project, setProject] = useState(initial);
    const [saved, setSaved] = useState(true);
    const pending = useRef<Project | null>(null);
    const [copyId] = useState(createId);

    const flush = useCallback(() => {
        if (!pending.current) return;
        setSaved(saveProject(pending.current));
        pending.current = null;
    }, []);

    const update = useCallback(
        (change: (project: Project) => Project) => {
            setProject((current) => {
                const next = { ...change(current), updatedAt: Date.now() };
                return origin && current.id === origin.id ? { ...next, id: copyId, origin } : next;
            });
        },
        [origin, copyId]
    );

    useEffect(() => {
        if (project === initial) return;
        pending.current = project;
        const timer = setTimeout(flush, SAVE_DELAY);
        return () => clearTimeout(timer);
    }, [project, initial, flush]);

    // Leaving within the delay must not lose the last keystrokes
    useEffect(() => {
        window.addEventListener('pagehide', flush);
        return () => {
            window.removeEventListener('pagehide', flush);
            flush();
        };
    }, [flush]);

    return { project, update, saved, own: project.id !== origin?.id };
}
