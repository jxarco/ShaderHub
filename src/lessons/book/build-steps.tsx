import { CircleCheck, CircleDashed } from 'lucide-react';
import { useCallback, useEffect, useMemo, useRef, useState, type PointerEvent, type ReactNode } from 'react';
import { ShaderCanvas } from '@/editor/shader-canvas';
import { useInspecting } from '@/editor/use-inspecting';
import type { Engine } from '@/engine/engine';
import type { Diagnostic } from '@/engine/types';
import type { Sources } from '@/format/templates';
import { cn } from '@/lib/utils';
import { hiddenCode, lessonProject, READER_PASS, subjectOf, type Scene } from '../lesson';
import { LessonCode, type LessonCodeHandle } from '../lesson-code';
import { LookContext } from '../look';
import { useLook } from '../use-look';
import { useBook } from './context';
import { readNumber, writeNumber } from './numbers';
import { ScrubContext } from './scrub';
import { Prose } from './text';
import { useTrace } from './use-trace';

/** What a task can look at to know if it is done. */
export interface Seen {
    /** What each line gives at the pixel that is being followed, by the name of its variable. */
    values: Record<string, number[]>;
    /** How bright a part of the picture is, from 0 to 1, between two columns that also go from 0 to 1. */
    brightness: (from: number, to: number) => number;
}

export interface BuildStep {
    id: string;
    title: string;
    /** Before the code. */
    text: ReactNode;
    /** Only the fragment code, like in the rest of the lesson. */
    code: Sources;
    task: {
        text: ReactNode;
        isDone: (seen: Seen) => boolean;
        /** What it teaches, once it is done. */
        done: ReactNode;
    };
}

/** A press that moves less than this is a click, and not a turn of the camera. */
const CLICK_DISTANCE = 4;
const CHECK_INTERVAL = 200;
const CHECK_WIDTH = 64;

/** Goes line by line while the picture stays in sight, with what each line gives at one pixel. */
export function BuildSteps({ partId, model, channels, steps }: { partId: string; steps: BuildStep[] } & Pick<Scene, 'model' | 'channels'>) {
    const { info, language, progress } = useBook();
    const { done, complete, setCode } = progress;
    const scene = useMemo<Scene>(() => ({ slug: info.slug, title: info.title, model, channels }), [info, model, channels]);
    const [activeId, setActiveId] = useState(steps[0].id);
    const active = steps.find(({ id }) => id === activeId)!;
    const doneId = (id: string) => `${partId}-${id}`;
    const keyOf = (id: string) => `${doneId(id)}:${language}`;
    const codeOf = (step: BuildStep) => progress.code[keyOf(step.id)] ?? step.code[language];
    const code = codeOf(active);
    const project = useMemo(() => lessonProject(scene, language, code), [scene, language, code]);

    const [engine, setEngine] = useState<Engine | null>(null);
    const [diagnostics, setDiagnostics] = useState<Diagnostic[]>([]);
    const inspection = useInspecting();
    const { canvas, selection, look } = useLook(code, inspection);

    const { toggle } = inspection;
    const activate = useCallback((id: string) => {
        setActiveId((current) => {
            if (current !== id) toggle(false);
            return id;
        });
    }, [toggle]);

    // The step that you are reading is the one in the picture
    const sections = useRef(new Map<string, HTMLElement>());
    useEffect(() => {
        let frame = 0;
        const update = () => {
            frame = 0;
            const line = innerHeight * 0.55;
            const reading = steps.findLast(({ id }) => (sections.current.get(id)?.getBoundingClientRect().top ?? Infinity) < line) ?? steps[0];
            activate(reading.id);
        };
        const schedule = () => {
            frame ||= requestAnimationFrame(update);
        };
        addEventListener('scroll', schedule, { passive: true });
        return () => {
            cancelAnimationFrame(frame);
            removeEventListener('scroll', schedule);
        };
    }, [steps, activate]);

    const [pixel, setPixel] = useState({ x: 0.58, y: 0.4 });
    /** Rises when the camera turns: the same pixel shows another place. */
    const [turns, setTurns] = useState(0);
    const traced = useTrace(engine, project, READER_PASS, pixel, turns);
    const hiddenLines = hiddenCode(scene, language).split('\n').length - 1;
    const values = useMemo(() => traced?.filter(({ line }) => line > hiddenLines).map((value) => ({ ...value, line: value.line - hiddenLines })) ?? null, [traced, hiddenLines]);

    const press = useRef<{ x: number; y: number } | null>(null);
    const release = (event: PointerEvent<HTMLElement>) => {
        const start = press.current;
        press.current = null;
        if (!start) return;
        if (Math.hypot(event.clientX - start.x, event.clientY - start.y) > CLICK_DISTANCE) return setTurns(turns + 1);
        if (inspection.inspecting) return;
        const bounds = event.currentTarget.getBoundingClientRect();
        setPixel({ x: (event.clientX - bounds.x) / bounds.width, y: (event.clientY - bounds.y) / bounds.height });
    };

    const sample = useRef<HTMLCanvasElement>(null);
    const checkedAt = useRef(0);
    const check = (current: Engine) => {
        const now = performance.now();
        if (done.includes(doneId(activeId)) || now - checkedAt.current < CHECK_INTERVAL) return;
        checkedAt.current = now;
        const small = (sample.current ??= document.createElement('canvas'));
        const context = small.getContext('2d', { willReadFrequently: true })!;
        Object.assign(small, { width: CHECK_WIDTH, height: CHECK_WIDTH });
        current.capture(small, READER_PASS);
        const { data } = context.getImageData(0, 0, CHECK_WIDTH, CHECK_WIDTH);
        const brightness = (from: number, to: number) => {
            let sum = 0;
            let count = 0;
            for (let i = 0; i < data.length; i += 4) {
                const x = ((i / 4) % CHECK_WIDTH) / CHECK_WIDTH;
                if (x < from || x >= to) continue;
                sum += data[i] + data[i + 1] + data[i + 2];
                count++;
            }
            return sum / (count * 3 * 255);
        };
        // By name, and without what the hidden code sets
        const seen = Object.fromEntries((values ?? []).map(({ expression, values }) => [expression, values]));
        if (!active.task.isDone({ values: seen, brightness })) return;
        const others = steps.every(({ id }) => id === activeId || done.includes(doneId(id)));
        complete(doneId(activeId), ...(others ? [partId] : []));
    };

    return (
        <div className="grid gap-x-8 gap-y-6 lg:grid-cols-[minmax(0,1fr)_minmax(0,min(42%,500px))]">
            <div className="sticky top-0 z-20 -mx-4 self-start bg-background px-4 pt-3 pb-2 lg:top-6 lg:order-2 lg:mx-0 lg:bg-transparent lg:p-0">
                <div
                    className="relative"
                    onPointerDown={(event) => {
                        press.current = event.target instanceof HTMLCanvasElement ? { x: event.clientX, y: event.clientY } : null;
                    }}
                    onPointerUp={release}
                >
                    <ShaderCanvas
                        ref={canvas}
                        inPage
                        patience={40}
                        label={`A ${subjectOf(scene)} drawn with the code of this step`}
                        className="aspect-[16/9] rounded-xl lg:aspect-square"
                        project={project}
                        inspecting={inspection.inspecting}
                        inspectTarget={inspection.target}
                        onStopInspecting={() => toggle(false)}
                        onDiagnostics={setDiagnostics}
                        onEngine={setEngine}
                        onFrame={check}
                    />
                    {!inspection.inspecting && (
                        <div aria-hidden className="pointer-events-none absolute size-4 -translate-1/2 rounded-full border-2 border-white outline-1 outline-black" style={{ left: `${pixel.x * 100}%`, top: `${pixel.y * 100}%` }} />
                    )}
                </div>
                <p className="mt-2 text-sm text-muted-foreground max-lg:hidden">
                    The numbers after each line are its value at the pixel in the circle. Click the picture to follow another one{model && `, or drag it to turn the ${model}`}.
                </p>
            </div>
            <div className="flex min-w-0 flex-col gap-16 lg:pb-[20vh]">
                {steps.map((step, i) => {
                    const current = step.id === activeId;
                    const key = keyOf(step.id);
                    return (
                        <Step
                            key={step.id}
                            number={i + 1}
                            step={step}
                            done={done.includes(doneId(step.id))}
                            // Only one step at a time has the picture
                            onEnter={() => activate(step.id)}
                            register={(element) => void (element ? sections.current.set(step.id, element) : sections.current.delete(step.id))}
                            code={codeOf(step)}
                            look={look}
                            editor={(ref) => (
                                <LessonCode
                                    ref={ref}
                                    scene={scene}
                                    language={language}
                                    id={key}
                                    code={codeOf(step)}
                                    changed={key in progress.code}
                                    onChange={(next) => setCode(key, next)}
                                    diagnostics={current ? diagnostics : NONE}
                                    inspection={{ ...inspection, inspecting: current && inspection.inspecting }}
                                    selection={current ? selection : null}
                                    values={current ? values : null}
                                />
                            )}
                        />
                    );
                })}
            </div>
        </div>
    );
}

const NONE: Diagnostic[] = [];

interface StepProps {
    number: number;
    step: BuildStep;
    done: boolean;
    onEnter: () => void;
    register: (element: HTMLElement | null) => void;
    code: string;
    look: (code: string) => void;
    editor: (ref: React.Ref<LessonCodeHandle>) => ReactNode;
}

function Step({ number, step, done, onEnter, register, code, look, editor }: StepProps) {
    const handle = useRef<LessonCodeHandle>(null);
    const numbers = useMemo(
        () => ({
            read: (name: string, i: number) => readNumber(code, name, i),
            write: (name: string, i: number, value: number, step: number) => handle.current?.edit((code) => writeNumber(code, name, i, value, step))
        }),
        [code]
    );
    return (
        // Before the click gets to what is inside
        <section ref={register} aria-label={step.title} className="flex flex-col gap-5" onPointerDownCapture={onEnter} onFocusCapture={onEnter}>
            <LookContext value={look}>
                <ScrubContext value={numbers}>
                    <Prose>
                        <h3 className="text-xl font-semibold tracking-tight">
                            <span className="text-muted-foreground">Step {number}.</span> {step.title}
                        </h3>
                        {step.text}
                    </Prose>
                    <div className="overflow-hidden rounded-xl border bg-card">{editor(handle)}</div>
                    <div className={cn('flex max-w-[680px] gap-3 rounded-xl border px-4 py-3.5 leading-relaxed', done ? 'border-success/50' : 'border-dashed')}>
                        {done ? <CircleCheck aria-label="Done" className="mt-0.5 size-5 shrink-0 text-success" /> : <CircleDashed aria-hidden className="mt-0.5 size-5 shrink-0 text-muted-foreground" />}
                        <div role="status">
                            <p className="font-medium">Try it</p>
                            <div>{step.task.text}</div>
                            {done && <div className="mt-2 text-muted-foreground">{step.task.done}</div>}
                        </div>
                    </div>
                </ScrubContext>
            </LookContext>
        </section>
    );
}
