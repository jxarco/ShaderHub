import { Maximize, Pause, Play, SkipBack } from 'lucide-react';
import { useEffect, useRef, useState } from 'react';
import { IconButton } from '@/components/icon-button';
import { Engine, type EngineStats } from '@/engine/engine';
import type { Diagnostic } from '@/engine/types';
import { hasMesh, type Project } from '@/format/project';
import { cn } from '@/lib/utils';

const COMPILE_DELAY = 200;

interface Props {
    project: Project;
    /** Pass to show instead of the final result. */
    viewedPassId: string | null;
    onDiagnostics: (diagnostics: Diagnostic[]) => void;
    onEngine: (engine: Engine | null) => void;
}

export function Preview({ project, viewedPassId, onDiagnostics, onEngine }: Props) {
    const frame = useRef<HTMLDivElement>(null);
    const [engine, setEngine] = useState<Engine | null>(null);
    const [problem, setProblem] = useState<string | null>(null);
    const [paused, setPaused] = useState(false);
    const [stats, setStats] = useState<EngineStats | null>(null);
    const { language } = project;

    useEffect(() => {
        let current: Engine | null = null;
        let cancelled = false;
        // A canvas is tied to its first graphics context, so each engine gets a new one
        const canvas = document.createElement('canvas');
        canvas.setAttribute('aria-label', 'Shader output');
        canvas.className = 'absolute inset-0 size-full touch-none';
        frame.current!.prepend(canvas);
        Engine.create(canvas, language, { onStats: setStats, onLost: setProblem }).then(
            (created) => {
                if (cancelled) return created.dispose();
                current = created;
                setProblem(null);
                setEngine(created);
                onEngine(created);
            },
            (error: unknown) => {
                if (!cancelled) setProblem(error instanceof Error ? error.message : String(error));
            }
        );
        return () => {
            cancelled = true;
            current?.dispose();
            canvas.remove();
            setEngine(null);
            onEngine(null);
        };
    }, [language, onEngine]);

    // The first compile is immediate. Later ones wait for a pause in typing
    const compiled = useRef<Engine | null>(null);
    useEffect(() => {
        if (!engine) return;
        let stale = false;
        const compile = async () => {
            compiled.current = engine;
            const diagnostics = await engine.setProject(project);
            if (!stale) onDiagnostics(diagnostics);
        };
        const timer = setTimeout(() => void compile(), compiled.current === engine ? COMPILE_DELAY : 0);
        return () => {
            stale = true;
            clearTimeout(timer);
        };
    }, [engine, project, onDiagnostics]);

    useEffect(() => engine?.view(viewedPassId), [engine, viewedPassId]);
    useEffect(() => engine?.setPaused(paused), [engine, paused]);

    return (
        <section aria-label="Preview" className="flex min-h-0 flex-1 flex-col">
            <div ref={frame} className={cn('relative min-h-0 flex-1 bg-black', hasMesh(project) && 'cursor-grab active:cursor-grabbing')}>
                {problem && (
                    <div role="alert" className="absolute inset-0 grid place-content-center gap-1 bg-card p-6 text-center">
                        <p className="font-medium">{problem}</p>
                        <p className="text-sm text-muted-foreground">
                            {language === 'wgsl' ? 'Try another browser, or start a GLSL shader instead.' : 'Try reloading the page or another browser.'}
                        </p>
                    </div>
                )}
            </div>
            <div className="flex items-center gap-1 border-b px-2 py-1.5">
                <IconButton label="Restart" onClick={() => engine?.restart()}>
                    <SkipBack />
                </IconButton>
                <IconButton label={paused ? 'Play' : 'Pause'} onClick={() => setPaused(!paused)}>
                    {paused ? <Play /> : <Pause />}
                </IconButton>
                {stats && (
                    <p className="flex min-w-0 flex-wrap gap-x-5 px-2 font-mono text-xs text-muted-foreground tabular-nums">
                        <span>{stats.time.toFixed(2)} s</span>
                        <span>{stats.fps} fps</span>
                        <span>
                            {stats.width} × {stats.height}
                        </span>
                    </p>
                )}
                <IconButton label="Full screen" className="ml-auto" onClick={() => void frame.current?.requestFullscreen()}>
                    <Maximize />
                </IconButton>
            </div>
        </section>
    );
}
