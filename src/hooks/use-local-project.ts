import { useCallback, useEffect, useRef, useState } from 'react';
import { deleteProject, saveProject } from '@/data/local-projects';
import { createId, type Origin, type Project } from '@/format/project';

const SAVE_DELAY = 400;

interface Options {
    /** It belongs to someone else, so the first change turns it into a copy with its own id. */
    origin?: Origin;
    /** It is just as it is in the account of its author, so there is nothing to save in this browser yet. */
    inAccount?: boolean;
}

/** A project that saves itself in this browser shortly after every change, until it is saved in an account. */
export function useLocalProject(initial: Project, { origin, inAccount = false }: Options) {
    const [project, setProject] = useState(initial);
    const [saved, setSaved] = useState(true);
    /** The last one that is the same as in the account. */
    const [clean, setClean] = useState(inAccount ? initial : null);
    const pending = useRef<Project | null>(null);
    const latest = useRef(project);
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

    /** After saving `sent` in an account. What was written meanwhile stays here, on top of it. */
    const settle = useCallback((sent: Project, { id, base, name }: { id: string; base: string; name: string }) => {
        const current = latest.current;
        const next = { ...current, id, base, name: current.name === sent.name ? name : current.name };
        pending.current = null;
        deleteProject(current.id);
        if (current === sent) setClean(next);
        // Right away: the editor can be closed by now
        else saveProject(next);
        setProject(next);
    }, []);

    /** Its name changed in the account, which is not a change to save. */
    const rename = useCallback(
        (name: string) => {
            const current = latest.current;
            const next = { ...current, name };
            if (current === clean) setClean(next);
            setProject(next);
        },
        [clean]
    );

    /** Forgets what this browser has, before leaving. */
    const drop = useCallback(() => {
        pending.current = null;
        deleteProject(latest.current.id);
    }, []);

    useEffect(() => {
        latest.current = project;
        if (project === initial || project === clean) return;
        pending.current = project;
        const timer = setTimeout(flush, SAVE_DELAY);
        return () => clearTimeout(timer);
    }, [project, initial, clean, flush]);

    // Leaving within the delay must not lose the last keystrokes
    useEffect(() => {
        window.addEventListener('pagehide', flush);
        return () => {
            window.removeEventListener('pagehide', flush);
            flush();
        };
    }, [flush]);

    return { project, update, settle, rename, drop, saved, own: project.id !== origin?.id, changed: project !== clean };
}
