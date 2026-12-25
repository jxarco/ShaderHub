import { useCallback, useEffect, useRef, useState } from 'react';
import { toast } from 'sonner';
import type { Engine, Size } from '@/engine/engine';
import type { Project } from '@/format/project';
import { drawClip, drawPicture, recordClip, takePicture, type Clip } from './export';
import { fileName, type Format } from './formats';

/** What to export: the picture of the canvas, that picture with another size, a clip drawn frame by frame, or one recorded live. */
export type Order = { kind: 'snapshot' } | { kind: 'picture'; size: Size } | { kind: 'clip'; clip: Clip; from: number } | { kind: 'live'; clip: Clip };

export interface Job {
    live: boolean;
    /** From 0 to 1. */
    progress: number;
    duration: number;
}

const inUnits = (bytes: number) => (bytes < 1e6 ? `${Math.ceil(bytes / 1e3)} kB` : `${(bytes / 1e6).toFixed(1)} MB`);

function download(file: Blob, name: string) {
    const link = Object.assign(document.createElement('a'), { href: URL.createObjectURL(file), download: name });
    link.click();
    // The browser needs it until the download starts
    setTimeout(() => URL.revokeObjectURL(link.href), 60_000);
}

/** Exports one thing at a time, and downloads it. */
export function useExport(engine: Engine | null, project: Project, paused: boolean) {
    const [job, setJob] = useState<Job | null>(null);
    const running = useRef<{ stop: AbortController; cancel: AbortController } | null>(null);

    // Leaving, or losing the canvas, cancels it
    useEffect(() => () => running.current?.cancel.abort(), [engine]);

    const wasPaused = useRef(paused);
    useEffect(() => void (wasPaused.current = paused), [paused]);

    const start = async (order: Order) => {
        if (!engine || running.current) return;
        const [stop, cancel] = [new AbortController(), new AbortController()];
        running.current = { stop, cancel };
        const live = order.kind === 'live';
        const duration = 'clip' in order ? order.clip.duration : 0;
        const onProgress = (progress: number) => setJob({ live, progress, duration });
        const format: Format = 'clip' in order ? order.clip.format : 'png';
        if (order.kind !== 'snapshot') onProgress(0);
        // The whole graphics card for the copy
        const alone = order.kind === 'clip' || order.kind === 'picture';
        if (alone) engine.setPaused(true);
        try {
            const file = await (order.kind === 'snapshot'
                ? takePicture(engine)
                : order.kind === 'picture'
                  ? drawPicture(project, engine, order.size, cancel.signal, onProgress)
                  : order.kind === 'clip'
                    ? drawClip(project, engine, order.clip, order.from, cancel.signal, onProgress)
                    : recordClip(engine, order.clip, stop.signal, cancel.signal, onProgress));
            if (cancel.signal.aborted) return;
            const name = fileName(project, format);
            download(file, name);
            toast.success(`${name} is ready`, { description: `${inUnits(file.size)}, in your downloads.` });
        } catch (error) {
            if (!cancel.signal.aborted) toast.error('It could not be exported', { description: error instanceof Error ? error.message : String(error) });
        } finally {
            running.current = null;
            if (alone) engine.setPaused(wasPaused.current);
            setJob(null);
        }
    };

    const stop = useCallback(() => running.current?.stop.abort(), []);
    const cancel = useCallback(() => running.current?.cancel.abort(), []);
    return { job, start, stop, cancel };
}
