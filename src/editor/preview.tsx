import { Maximize, Pause, Play, SkipBack, Square } from 'lucide-react';
import { useEffect, useRef, useState, type ReactNode } from 'react';
import { IconButton } from '@/components/icon-button';
import { Button } from '@/components/ui/button';
import type { Engine, EngineStats } from '@/engine/engine';
import type { Diagnostic } from '@/engine/types';
import type { InspectTarget } from '@/engine/inspect';
import { ExportDialog } from '@/export/export-dialog';
import { useExport, type Job } from '@/export/use-export';
import type { Project } from '@/format/project';
import { ShaderCanvas } from './shader-canvas';

interface Props {
    project: Project;
    engine: Engine | null;
    /** Pass to show instead of the final result. */
    viewedPassId: string | null;
    /** Whether the code has errors, and the canvas shows an older version. */
    broken: boolean;
    inspecting: boolean;
    inspectTarget: InspectTarget | null;
    onStopInspecting: () => void;
    onDiagnostics: (diagnostics: Diagnostic[]) => void;
    onEngine: (engine: Engine | null) => void;
    /** What else can be done with the shader. */
    actions: ReactNode;
}

export function Preview({ engine, broken, actions, ...canvas }: Props) {
    const frame = useRef<HTMLDivElement>(null);
    const [paused, setPaused] = useState(false);
    const [stats, setStats] = useState<EngineStats | null>(null);

    const { job, start, stop, cancel } = useExport(engine, canvas.project, paused);

    useEffect(() => engine?.setPaused(paused), [engine, paused]);

    return (
        <section aria-label="Preview" className="flex min-h-0 flex-1 flex-col">
            <ShaderCanvas ref={frame} label="Shader output" className="min-h-0 flex-1" onStats={setStats} {...canvas} />
            <div className="flex items-center gap-1 border-b px-2 py-1.5">
                <IconButton label="Restart" disabled={job?.live === false} onClick={() => engine?.restart()}>
                    <SkipBack />
                </IconButton>
                <IconButton label={paused ? 'Play' : 'Pause'} disabled={job?.live === false} onClick={() => setPaused(!paused)}>
                    {paused ? <Play /> : <Pause />}
                </IconButton>
                {job ? (
                    <Progress job={job} onStop={stop} onCancel={cancel} />
                ) : stats && (
                    <p className="flex min-w-0 flex-wrap gap-x-5 px-2 font-mono text-xs text-muted-foreground tabular-nums">
                        <span>{stats.time.toFixed(2)} s</span>
                        <span>{stats.fps} fps</span>
                        <span>
                            {stats.width} × {stats.height}
                        </span>
                    </p>
                )}
                <div className="ml-auto flex shrink-0 gap-1">
                    {!job && <ExportDialog project={canvas.project} engine={engine} broken={broken} onExport={(order) => void start(order)} />}
                    {!job && actions}
                    <IconButton label="Full screen" onClick={() => void frame.current?.requestFullscreen()}>
                        <Maximize />
                    </IconButton>
                </div>
            </div>
        </section>
    );
}

/** In the place of the numbers, so what is being recorded stays in sight. */
function Progress({ job: { live, progress, duration }, onStop, onCancel }: { job: Job; onStop: () => void; onCancel: () => void }) {
    return (
        <div className="flex min-w-0 flex-1 items-center gap-2 px-2 text-xs">
            {live && <span aria-hidden className="size-2 shrink-0 rounded-full bg-destructive motion-safe:animate-pulse" />}
            <span className="font-mono whitespace-nowrap tabular-nums">{live ? `${(progress * duration).toFixed(1)} s` : `${Math.floor(progress * 100)}%`}</span>
            <div role="progressbar" aria-label={live ? 'Recording' : 'Exporting'} aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.floor(progress * 100)} className="h-1 min-w-4 flex-1 overflow-hidden rounded-full bg-secondary">
                <div className="h-full bg-foreground" style={{ width: `${progress * 100}%` }} />
            </div>
            {live && (
                <Button size="sm" onClick={onStop}>
                    <Square className="fill-current" /> Stop
                </Button>
            )}
            <Button size="sm" variant="ghost" onClick={onCancel}>
                Cancel
            </Button>
        </div>
    );
}
