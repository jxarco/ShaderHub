import { Maximize, Pause, Play, SkipBack } from 'lucide-react';
import { useEffect, useRef, useState } from 'react';
import { IconButton } from '@/components/icon-button';
import type { Engine, EngineStats } from '@/engine/engine';
import type { Diagnostic } from '@/engine/types';
import type { InspectTarget } from '@/engine/inspect';
import type { Project } from '@/format/project';
import { ShaderCanvas } from './shader-canvas';

interface Props {
    project: Project;
    engine: Engine | null;
    /** Pass to show instead of the final result. */
    viewedPassId: string | null;
    inspecting: boolean;
    inspectTarget: InspectTarget | null;
    onStopInspecting: () => void;
    onDiagnostics: (diagnostics: Diagnostic[]) => void;
    onEngine: (engine: Engine | null) => void;
}

export function Preview({ engine, viewedPassId, ...canvas }: Props) {
    const frame = useRef<HTMLDivElement>(null);
    const [paused, setPaused] = useState(false);
    const [stats, setStats] = useState<EngineStats | null>(null);

    useEffect(() => engine?.view(viewedPassId), [engine, viewedPassId]);
    useEffect(() => engine?.setPaused(paused), [engine, paused]);

    return (
        <section aria-label="Preview" className="flex min-h-0 flex-1 flex-col">
            <ShaderCanvas ref={frame} label="Shader output" className="min-h-0 flex-1" onStats={setStats} {...canvas} />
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
