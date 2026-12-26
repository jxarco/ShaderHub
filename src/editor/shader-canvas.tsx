import { Play } from 'lucide-react';
import { useEffect, useRef, useState, type Ref } from 'react';
import { Button } from '@/components/ui/button';
import { imageUrl } from '@/data/images';
import { getSettings, useSettings } from '@/data/settings';
import { Engine, type EngineStats } from '@/engine/engine';
import type { InspectMode, InspectTarget } from '@/engine/inspect';
import type { Diagnostic } from '@/engine/types';
import { ASPECTS, DEFAULT_VOLUME_SIZE, hasCamera, outputPass, type Project } from '@/format/project';
import { cn } from '@/lib/utils';
import { useBlocked } from '@/hooks/use-player';
import { InspectBar } from './inspect-bar';
import { SliceBar } from './slice-bar';
import { useInspection } from './use-inspection';
import { ValueProbe } from './value-probe';

const COMPILE_DELAY = 200;

interface Props {
    ref?: Ref<HTMLDivElement>;
    project: Project;
    label: string;
    className?: string;
    /** Part of a page that scrolls: leaves it the wheel and vertical swipes, and stops while out of sight. */
    inPage?: boolean;
    /** Only for one in a page. The others are paused from their engine. */
    paused?: boolean;
    /** What to do when it cannot run here. */
    advice?: string;
    /** Pass to show instead of the final result. */
    viewedPassId?: string | null;
    /** How long to wait for a pause in typing, in milliseconds. */
    patience?: number;
    inspecting: boolean;
    inspectTarget: InspectTarget | null;
    onStopInspecting: () => void;
    onDiagnostics: (diagnostics: Diagnostic[]) => void;
    onEngine?: (engine: Engine | null) => void;
    onStats?: (stats: EngineStats) => void;
    onFrame?: (engine: Engine) => void;
}

/** Runs a project, shows errors that stop it from running, and the value being inspected. */
export function ShaderCanvas({ ref, project, label, className, inPage = false, paused = false, advice, viewedPassId = null, patience = COMPILE_DELAY, inspecting, inspectTarget, onStopInspecting, onDiagnostics, onEngine, onStats, onFrame }: Props) {
    const frame = useRef<HTMLDivElement>(null);
    const [engine, setEngine] = useState<Engine | null>(null);
    const [problem, setProblem] = useState<string | null>(null);
    const [mode, setMode] = useState<InspectMode>('direct');
    const { outcome, probe, pinned, setProbe, handlers } = useInspection(engine, project, inspecting ? inspectTarget : null, mode);
    const { language } = project;
    const aspect = project.aspect && ASPECTS[project.aspect];
    const { antialiasing, resolution } = useSettings();
    const blocked = useBlocked(engine);
    const [depth, setDepth] = useState(0.5);
    const inspectedId = inspecting && outcome?.status !== 'unsupported' ? outcome?.passId : undefined;
    const shownId = inspectedId ?? viewedPassId ?? outputPass(project)?.id;
    const volume = project.passes.find(({ id, type }) => type === 'volume' && id === shownId);

    const events = useRef({ onEngine, onStats, onFrame });
    useEffect(() => {
        events.current = { onEngine, onStats, onFrame };
    });

    useEffect(() => {
        let current: Engine | null = null;
        let cancelled = false;
        // A canvas is tied to its first graphics context, so each engine gets a new one
        const canvas = document.createElement('canvas');
        canvas.setAttribute('aria-label', label);
        canvas.setAttribute('role', 'img');
        canvas.className = cn('absolute inset-0 size-full', inPage ? 'touch-pan-y' : 'touch-none');
        frame.current!.prepend(canvas);
        Engine.create(
            canvas,
            language,
            {
                onStats: (stats) => events.current.onStats?.(stats),
                onFrame: () => current && events.current.onFrame?.(current),
                onLost: setProblem,
                onProbe: setProbe
            },
            { ignoreWheel: inPage, textureUrl: imageUrl, samples: getSettings().antialiasing, resolution: getSettings().resolution }
        ).then(
            (created) => {
                if (cancelled) return created.dispose();
                current = created;
                setProblem(null);
                setEngine(created);
                events.current.onEngine?.(created);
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
            events.current.onEngine?.(null);
        };
    }, [language, label, inPage, setProbe]);

    useEffect(() => engine?.view(viewedPassId), [engine, viewedPassId]);
    useEffect(() => engine?.setSlice(depth), [engine, depth]);
    useEffect(() => engine?.adjust({ samples: antialiasing, resolution }), [engine, antialiasing, resolution]);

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
        const timer = setTimeout(() => void compile(), compiled.current === engine ? patience : 0);
        return () => {
            stale = true;
            clearTimeout(timer);
        };
    }, [engine, project, onDiagnostics, antialiasing, patience]);

    // Moving a control should not wait for the compiler
    useEffect(() => engine?.setValues(project), [engine, project]);

    useEffect(() => {
        if (!engine || !inPage) return;
        if (paused) return engine.setPaused(true);
        const observer = new IntersectionObserver(([entry]) => engine.setPaused(!entry.isIntersecting));
        observer.observe(frame.current!);
        return () => observer.disconnect();
    }, [engine, inPage, paused]);

    return (
        <div ref={ref} className={cn('@container relative overflow-hidden bg-black', inspecting ? 'cursor-crosshair' : hasCamera(project) && !volume && 'cursor-grab active:cursor-grabbing', className)} {...handlers}>
            <div className="absolute inset-0 grid place-items-center [container-type:size]">
                <div ref={frame} className={cn('relative', !aspect && 'size-full')} style={aspect ? { aspectRatio: aspect, width: `min(100cqw, ${aspect * 100}cqh)` } : undefined}>
                    {inspecting && probe && outcome?.status === 'shown' && <ValueProbe probe={probe} type={outcome.type} pinned={pinned} />}
                </div>
            </div>
            {inspecting && <InspectBar outcome={outcome} mode={mode} onMode={setMode} onStop={onStopInspecting} />}
            {volume && !problem && <SliceBar size={volume.size ?? DEFAULT_VOLUME_SIZE} depth={depth} inspecting={inspecting} onChange={setDepth} />}
            {blocked && !problem && (
                <div className="absolute inset-0 grid place-items-center">
                    <Button size="lg" onClick={() => engine?.inputs.unblock()}>
                        <Play /> Play with sound
                    </Button>
                </div>
            )}
            {problem && (
                <div role="alert" className="absolute inset-0 grid place-content-center gap-1 bg-card p-6 text-center">
                    <p className="font-medium">{problem}</p>
                    <p className="text-sm text-muted-foreground">
                        {advice ?? (language === 'wgsl' ? 'Try another browser, or use GLSL instead.' : 'Try reloading the page or another browser.')}
                    </p>
                </div>
            )}
        </div>
    );
}
