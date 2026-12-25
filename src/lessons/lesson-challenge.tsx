import { CircleCheck } from 'lucide-react';
import { useCallback, useEffect, useMemo, useRef, useState, type PointerEvent, type Ref } from 'react';
import { Button } from '@/components/ui/button';
import { ShaderCanvas } from '@/editor/shader-canvas';
import { useInspecting } from '@/editor/use-inspecting';
import type { Engine } from '@/engine/engine';
import type { Diagnostic } from '@/engine/types';
import type { Language } from '@/format/project';
import { cn } from '@/lib/utils';
import { lessonProject, READER_PASS, type LessonChallenge as Challenge, type Scene } from './lesson';
import { LessonCode } from './lesson-code';
import { LookContext } from './look';
import { matchScore } from './match';
import { useLook } from './use-look';
import type { LessonProgress } from './use-progress';

const START_PASS = 'start';
const TARGET_PASS = 'target';
/** Close enough: nobody can see the difference. */
const SOLVED = 0.95;
const COMPARE_INTERVAL = 200;
/** The pictures are compared at this width. */
const COMPARE_WIDTH = 160;

interface Props {
    scene: Scene;
    challenge: Challenge;
    language: Language;
    progress: LessonProgress;
    /** Under what it goes. */
    heading?: 'h2' | 'h3';
}

export function LessonChallenge({ scene, challenge, language, progress, heading: Heading = 'h2' }: Props) {
    const key = `${challenge.id}:${language}`;
    const code = progress.code[key] ?? challenge.start[language];

    const [diagnostics, setDiagnostics] = useState<Diagnostic[]>([]);
    const [engine, setEngine] = useState<Engine | null>(null);
    const [hints, setHints] = useState(0);
    const inspection = useInspecting();
    const { canvas, selection, look } = useLook(code, inspection);
    const { target, score, onFrame } = useMatch();

    const project = useMemo(
        () => lessonProject(scene, language, code, { [START_PASS]: challenge.start[language], [TARGET_PASS]: challenge.target[language] }),
        [scene, language, code, challenge]
    );

    const solved = score !== null && score >= SOLVED;
    const { complete } = progress;
    useEffect(() => {
        if (solved) complete(challenge.id);
    }, [solved, complete, challenge]);

    return (
        <LookContext value={look}>
            <div className="flex flex-col gap-4">
                <div className="max-w-[660px]">
                    <Heading className={cn('mb-1.5 font-semibold tracking-tight', Heading === 'h2' ? 'text-2xl' : 'text-xl')}>{challenge.title}</Heading>
                    <div className="text-[17px] leading-[1.65]">{challenge.task}</div>
                </div>
                <div className="grid grid-cols-2 gap-3 sm:gap-4">
                    <figure className="min-w-0">
                        <TargetView canvas={target} engine={engine} label={`The ${scene.model} to match`} />
                        <figcaption className="mt-2 text-sm text-muted-foreground">Target</figcaption>
                    </figure>
                    <figure className="min-w-0">
                        <ShaderCanvas
                            ref={canvas}
                            inPage
                            label={`Your ${scene.model}`}
                            className="aspect-square rounded-xl sm:aspect-14/9"
                            project={project}
                            inspecting={inspection.inspecting}
                            inspectTarget={inspection.target}
                            onStopInspecting={() => inspection.toggle(false)}
                            onDiagnostics={setDiagnostics}
                            onEngine={setEngine}
                            onFrame={onFrame}
                        />
                        <figcaption className="mt-2 text-sm text-muted-foreground">Yours</figcaption>
                    </figure>
                </div>
                <Match score={score} />
                {solved && (
                    <p role="status" className="flex max-w-[660px] items-start gap-2.5 text-[17px] leading-[1.65]">
                        <CircleCheck className="mt-1 size-5 shrink-0 text-success" />
                        <span>{challenge.solved}</span>
                    </p>
                )}
                <div className="overflow-hidden rounded-xl border bg-card">
                    <LessonCode
                        scene={scene}
                        language={language}
                        id={key}
                        code={code}
                        changed={key in progress.code}
                        onChange={(next) => progress.setCode(key, next)}
                        diagnostics={diagnostics}
                        inspection={inspection}
                        selection={selection}
                    >
                        {hints < challenge.hints.length && (
                            <Button variant="outline" onClick={() => setHints(hints + 1)}>
                                {hints === challenge.hints.length - 1 ? 'Show the solution' : hints ? 'Show another hint' : 'Show a hint'}
                            </Button>
                        )}
                    </LessonCode>
                </div>
                {hints > 0 && (
                    <ol aria-live="polite" className="flex max-w-[660px] list-decimal flex-col gap-3 pl-6 text-[17px] leading-[1.65] marker:text-muted-foreground">
                        {challenge.hints.slice(0, hints).map(({ text, code }, i) => (
                            <li key={i}>
                                {text}
                                {code && <pre className="mt-2 overflow-x-auto rounded-lg border bg-card px-4 py-3 font-mono text-[13px] leading-[1.7]">{code[language]}</pre>}
                            </li>
                        ))}
                    </ol>
                )}
            </div>
        </LookContext>
    );
}

/** Copies the target from the engine that draws the code of the reader, and compares both. */
function useMatch() {
    const target = useRef<HTMLCanvasElement>(null);
    const [score, setScore] = useState<number | null>(null);
    const samples = useRef<Record<string, HTMLCanvasElement>>({});
    const comparedAt = useRef(0);

    const onFrame = useCallback((engine: Engine) => {
        const view = target.current;
        if (!view) return;
        const ratio = Math.min(devicePixelRatio, 2);
        const [width, height] = [Math.round(view.clientWidth * ratio), Math.round(view.clientHeight * ratio)];
        if (!width || !height) return;
        if (view.width !== width || view.height !== height) Object.assign(view, { width, height });
        engine.capture(view, TARGET_PASS);

        const now = performance.now();
        if (now - comparedAt.current < COMPARE_INTERVAL) return;
        comparedAt.current = now;
        const sampleHeight = Math.round((COMPARE_WIDTH * height) / width);
        const [start, wanted, current] = [START_PASS, TARGET_PASS, READER_PASS].map((passId) => {
            const canvas = (samples.current[passId] ??= document.createElement('canvas'));
            const context = canvas.getContext('2d', { willReadFrequently: true })!;
            // Resizing also clears it
            Object.assign(canvas, { width: COMPARE_WIDTH, height: sampleHeight });
            engine.capture(canvas, passId);
            return context.getImageData(0, 0, COMPARE_WIDTH, sampleHeight).data;
        });
        setScore(Math.round(matchScore(start, wanted, current) * 100) / 100);
    }, []);

    return { target, score, onFrame };
}

/** Drawn by the engine of the other canvas, so both always share the camera. */
function TargetView({ canvas, engine, label }: { canvas: Ref<HTMLCanvasElement>; engine: Engine | null; label: string }) {
    const last = useRef<{ x: number; y: number } | null>(null);
    const release = () => (last.current = null);
    return (
        <canvas
            ref={canvas}
            role="img"
            aria-label={label}
            className="block aspect-square w-full cursor-grab touch-pan-y rounded-xl bg-black active:cursor-grabbing sm:aspect-14/9"
            onPointerDown={(event) => {
                event.currentTarget.setPointerCapture(event.pointerId);
                last.current = { x: event.clientX, y: event.clientY };
            }}
            onPointerMove={(event: PointerEvent) => {
                if (!last.current) return;
                engine?.orbit(event.clientX - last.current.x, event.clientY - last.current.y);
                last.current = { x: event.clientX, y: event.clientY };
            }}
            onPointerUp={release}
            onPointerCancel={release}
        />
    );
}

function Match({ score }: { score: number | null }) {
    const percent = Math.round((score ?? 0) * 100);
    return (
        <div className="flex items-center gap-4.5">
            <span id="match">Match</span>
            <div role="progressbar" aria-labelledby="match" aria-valuenow={percent} aria-valuemin={0} aria-valuemax={100} className="h-2 flex-1 rounded-sm bg-secondary">
                <div className="h-2 rounded-sm bg-foreground transition-[width]" style={{ width: `${percent}%` }} />
            </div>
            <span className="w-[4ch] text-right font-mono font-medium tabular-nums">{score === null ? '-' : `${percent}%`}</span>
        </div>
    );
}
