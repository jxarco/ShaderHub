import { useEffect, useRef, useState } from 'react';
import { imageUrl } from '@/data/images';
import type { Engine } from '@/engine/engine';
import { statementsIn, Tracer, type Traced } from '@/engine/trace';
import type { Project } from '@/format/project';

const DELAY = 50;
const WIDTH = 512;

/** What each line of a pass gives at one pixel, from 0 to 1. Null until it is known. */
export function useTrace(source: Engine | null, project: Project, passId: string, pixel: { x: number; y: number }, revision: unknown): Traced[] | null {
    const [traced, setTraced] = useState<Traced[] | null>(null);
    const tracer = useRef<{ key: string; opening: Promise<Tracer> } | null>(null);

    const close = () => {
        void tracer.current?.opening.then((old) => old.dispose()).catch(() => {});
        tracer.current = null;
    };
    useEffect(() => close, []);

    useEffect(() => {
        if (!source) return;
        const abort = new AbortController();
        const follow = async () => {
            const { width, height } = source.size;
            if (!width || !height) return;
            // The same shape as the canvas, or the pixel would be another one
            const size = { width: WIDTH, height: Math.round((WIDTH * height) / width) };
            const key = `${project.language} ${size.height}`;
            if (tracer.current?.key !== key) {
                close();
                tracer.current = { key, opening: Tracer.create(project.language, size, imageUrl) };
            }
            const opened = await tracer.current.opening;
            if (abort.signal.aborted) return;
            const code = project.passes.find(({ id }) => id === passId)?.code ?? '';
            const next = await opened.trace(project, passId, statementsIn(code), source, pixel, abort.signal);
            if (next && !abort.signal.aborted) setTraced(next);
        };
        const timer = setTimeout(() => void follow().catch(() => {}), DELAY);
        return () => {
            clearTimeout(timer);
            abort.abort();
        };
    }, [source, project, passId, pixel, revision]);

    return traced;
}
