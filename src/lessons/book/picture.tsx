import { useEffect, useRef } from 'react';
import { imageUrl } from '@/data/images';
import { Engine } from '@/engine/engine';
import type { Project } from '@/format/project';

/** One at a time: every engine takes a graphics context, and there are few of them. */
let queue: Promise<unknown> = Promise.resolve();

async function draw(project: Project, target: HTMLCanvasElement, isGone: () => boolean) {
    if (isGone()) return;
    const engine = await Engine.create(document.createElement('canvas'), project.language, {}, { size: { width: target.width, height: target.height }, textureUrl: imageUrl });
    try {
        await engine.setProject(project);
        engine.drawAt(0, 1 / 60, 0);
        if (!isGone()) engine.snapshot(target);
    } finally {
        engine.dispose();
    }
}

/** A shader that does not move, drawn only once. */
export function Picture({ project, label, className }: { project: Project; label: string; className?: string }) {
    const canvas = useRef<HTMLCanvasElement>(null);
    useEffect(() => {
        let gone = false;
        // Without it, the text of the lesson still says what it shows
        queue = queue.then(() => draw(project, canvas.current!, () => gone)).catch(() => {});
        return () => {
            gone = true;
        };
    }, [project]);
    return <canvas ref={canvas} width={480} height={480} role="img" aria-label={label} className={className} />;
}
