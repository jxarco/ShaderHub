import { useEffect, useEffectEvent, useRef, useState } from 'react';
import { imageUrl } from '@/data/images';
import { getSettings } from '@/data/settings';
import type { Engine } from '@/engine/engine';
import { ASPECTS, type Project } from '@/format/project';
import { cn } from '@/lib/utils';

interface Props {
    /** Saved picture, shown until the shader draws, and whenever it cannot run. */
    picture: string | null;
    active: boolean;
    /** The shader to run, or null when it needs something this version does not have. */
    load: () => Project | null | Promise<Project | null>;
}

/** The picture of a card, which runs its shader while active. */
export function LivePicture({ picture, active, load }: Props) {
    const frame = useRef<HTMLSpanElement>(null);
    const [drawn, setDrawn] = useState(false);
    const loadProject = useEffectEvent(load);

    useEffect(() => {
        if (!active) return;
        let engine: Engine | null = null;
        let cancelled = false;
        const canvas = document.createElement('canvas');
        canvas.className = 'size-full';

        const stop = () => {
            cancelled = true;
            engine?.dispose();
            engine = null;
            canvas.remove();
            setDrawn(false);
        };
        const run = async (loading: ReturnType<typeof load>) => {
            // The engine is only downloaded by who uses it
            const [{ Engine, intrusions }, project] = await Promise.all([import('@/engine/engine'), loading]);
            if (!project || cancelled || intrusions(project).length) return;
            // Cards are 16:9, and nothing is wider than that
            if (project.aspect) Object.assign(canvas.style, { width: 'auto', aspectRatio: ASPECTS[project.aspect] });
            frame.current!.append(canvas);
            const { antialiasing, resolution } = getSettings();
            const created = await Engine.create(canvas, project.language, { onFrame: () => setDrawn(true), onLost: stop }, { ignoreWheel: true, textureUrl: imageUrl, samples: antialiasing, resolution });
            if (cancelled) return created.dispose();
            engine = created;
            const errors = await engine.setProject(project);
            if (errors.length) stop();
        };
        // The picture is still there, so there is nothing to tell
        run(loadProject()).catch(stop);
        return stop;
    }, [active]);

    return (
        <span className="relative block aspect-video w-full overflow-hidden rounded-xl bg-secondary">
            {picture && <img src={picture} alt="" loading="lazy" className="size-full object-cover" />}
            {active && <span ref={frame} aria-hidden className={cn('pointer-events-none absolute inset-0 flex justify-center bg-black transition-opacity duration-200', !drawn && 'opacity-0')} />}
        </span>
    );
}
