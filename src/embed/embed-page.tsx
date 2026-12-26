import { Maximize, Mic, Pause, Play, SkipBack, Video, Volume2 } from 'lucide-react';
import { useCallback, useRef, useState, type ReactNode } from 'react';
import { IconButton } from '@/components/icon-button';
import { Button } from '@/components/ui/button';
import { openCommunityShader, type OpenedShader } from '@/data/community';
import { ShaderCanvas } from '@/editor/shader-canvas';
import { intrusions, type Engine, type EngineStats, type Intrusion } from '@/engine/engine';
import type { Diagnostic } from '@/engine/types';
import { useRequest } from '@/hooks/use-request';
import { BAR_HEIGHT, type Embedded } from './address';

const ignore = () => {};

/** A public shader inside of the page of someone else. It has no router: its links open the site in another tab. */
export function EmbedPage({ id, controls }: Embedded) {
    const { data, failed, retry } = useRequest(useCallback(async () => ({ opened: id ? await openCommunityShader(id) : null }), [id]));
    if (failed) {
        return (
            <Notice text="This shader could not be loaded">
                <Button size="sm" variant="outline" onClick={retry}>
                    Try again
                </Button>
            </Notice>
        );
    }
    if (!data) return <Notice busy text="Opening the shader" />;
    if (!data.opened) {
        return (
            <Notice text="This shader is private, or it was deleted">
                <Button asChild size="sm" variant="outline">
                    <a href="/explore" target="_blank" rel="noopener">
                        See others in ShaderHub
                    </a>
                </Button>
            </Notice>
        );
    }
    return <EmbeddedShader opened={data.opened} controls={controls} />;
}

function Notice({ text, busy = false, children }: { text: string; busy?: boolean; children?: ReactNode }) {
    return (
        <main aria-busy={busy} className="grid h-dvh place-content-center justify-items-center gap-3 bg-background p-4 text-center text-sm">
            <p role="status" className={busy ? 'text-muted-foreground' : undefined}>
                {text}
            </p>
            {children}
        </main>
    );
}

function EmbeddedShader({ opened: { shader, project }, controls }: { opened: OpenedShader; controls: boolean }) {
    const frame = useRef<HTMLDivElement>(null);
    const [waitsFor] = useState(() => intrusions(project));
    /** Nothing makes a noise, or asks for a camera, in the page of someone else without a click. */
    const [started, setStarted] = useState(!waitsFor.length);
    const [engine, setEngine] = useState<Engine | null>(null);
    const [paused, setPaused] = useState(false);
    const [stats, setStats] = useState<EngineStats | null>(null);
    const [diagnostics, setDiagnostics] = useState<Diagnostic[]>([]);
    const title = `${shader.name} by ${shader.author.name}`;
    return (
        <main className="flex h-dvh flex-col overflow-hidden">
            <title>{`${title} - ShaderHub`}</title>
            {started ? (
                <ShaderCanvas
                    ref={frame}
                    inPage
                    paused={paused}
                    project={project}
                    label={title}
                    advice={project.language === 'wgsl' ? 'It needs WebGPU. Try another browser.' : undefined}
                    className="min-h-0 flex-1 bg-transparent"
                    inspecting={false}
                    inspectTarget={null}
                    onStopInspecting={ignore}
                    onDiagnostics={setDiagnostics}
                    onEngine={setEngine}
                    onStats={setStats}
                />
            ) : (
                <Cover picture={shader.picture} waitsFor={waitsFor} onStart={() => setStarted(true)} />
            )}
            {controls && (
                <div className="@container shrink-0 bg-background" style={{ height: BAR_HEIGHT }}>
                    <div className="flex h-full items-center gap-1 border-t px-2">
                        <IconButton label="Restart" disabled={!engine} onClick={() => engine?.restart()}>
                            <SkipBack />
                        </IconButton>
                        <IconButton label={paused ? 'Play' : 'Pause'} disabled={!engine} onClick={() => setPaused(!paused)}>
                            {paused ? <Play /> : <Pause />}
                        </IconButton>
                        {diagnostics.length ? (
                            <p role="status" title={diagnostics[0].message} className="min-w-0 truncate px-2 text-xs text-destructive">
                                {diagnostics[0].message}
                            </p>
                        ) : (
                            stats && (
                                <p className="flex shrink-0 gap-x-4 px-2 font-mono text-xs text-muted-foreground tabular-nums @max-sm:hidden">
                                    <span>{stats.time.toFixed(2)} s</span>
                                    <span>{stats.fps} fps</span>
                                </p>
                            )
                        )}
                        <a
                            href={`/shader/${encodeURIComponent(shader.id)}`}
                            target="_blank"
                            rel="noopener"
                            title={`${title}. Open it in ShaderHub`}
                            className="ml-auto flex min-w-0 items-center gap-2 rounded-md px-2 py-1 text-sm outline-none hover:bg-secondary focus-visible:ring-3 focus-visible:ring-ring/50"
                        >
                            <span className="min-w-0 truncate">
                                <span className="font-medium">{shader.name}</span> <span className="text-muted-foreground">by {shader.author.name}</span>
                            </span>
                            <img src="/favicon.png" alt="Open it in ShaderHub" className="size-5 shrink-0" />
                        </a>
                        {/* The other page decides whether it can */}
                        {document.fullscreenEnabled && (
                            <IconButton label="Full screen" disabled={!engine} onClick={() => void frame.current?.requestFullscreen()}>
                                <Maximize />
                            </IconButton>
                        )}
                    </div>
                </div>
            )}
        </main>
    );
}

const WAITS: Record<Intrusion, { label: string; Icon: typeof Mic }> = {
    sound: { label: 'Play with sound', Icon: Volume2 },
    microphone: { label: 'Play with your microphone', Icon: Mic },
    webcam: { label: 'Play with your webcam', Icon: Video }
};

function Cover({ picture, waitsFor, onStart }: { picture: string | null; waitsFor: Intrusion[]; onStart: () => void }) {
    // The one that asks for more
    const { label, Icon } = WAITS[(['webcam', 'microphone', 'sound'] as const).find((what) => waitsFor.includes(what))!];
    return (
        <div className="relative grid min-h-0 flex-1 place-items-center bg-black">
            {picture && <img src={picture} alt="" className="absolute inset-0 size-full object-contain" />}
            <Button size="lg" className="relative" onClick={onStart}>
                <Icon /> {label}
            </Button>
        </div>
    );
}
