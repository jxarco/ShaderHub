import { Check } from 'lucide-react';
import { useMemo, useState } from 'react';
import { Button } from '@/components/ui/button';
import { ShaderCanvas } from '@/editor/shader-canvas';
import { useInspecting } from '@/editor/use-inspecting';
import type { Diagnostic } from '@/engine/types';
import type { Language } from '@/format/project';
import { cn } from '@/lib/utils';
import { lessonProject, type Lesson } from './lesson';
import { LessonCode } from './lesson-code';
import { LookContext } from './look';
import { useLook } from './use-look';
import type { LessonProgress } from './use-progress';

interface Props {
    lesson: Lesson;
    language: Language;
    progress: LessonProgress;
    stepId: string;
    onStep: (id: string) => void;
    /** After the last step. */
    onFinish: () => void;
}

export function LessonSteps({ lesson, language, progress, stepId, onStep, onFinish }: Props) {
    const { steps } = lesson;
    const index = steps.findIndex(({ id }) => id === stepId);
    const step = steps[index];
    const key = `${step.id}:${language}`;
    const code = progress.code[key] ?? step.code[language];

    const [diagnostics, setDiagnostics] = useState<Diagnostic[]>([]);
    const inspection = useInspecting();
    const { canvas, selection, look } = useLook(code, inspection);
    const project = useMemo(() => lessonProject(lesson, language, code), [lesson, language, code]);

    const select = (id: string) => {
        inspection.toggle(false);
        onStep(id);
    };

    return (
        <div className="flex flex-col gap-7">
            <div className="overflow-hidden rounded-xl border bg-card">
                <div className="grid grid-cols-[repeat(auto-fit,minmax(min(170px,100%),1fr))] border-b">
                    {steps.map(({ id, title }, i) => (
                        <button
                            key={id}
                            type="button"
                            aria-current={id === step.id ? 'step' : undefined}
                            onClick={() => select(id)}
                            className={cn(
                                'flex min-h-12 items-center gap-2 px-4.5 py-2 text-left text-sm font-medium outline-none hover:text-foreground focus-visible:ring-3 focus-visible:ring-ring/50 focus-visible:ring-inset',
                                id === step.id ? 'bg-secondary' : 'text-muted-foreground'
                            )}
                        >
                            {i + 1}. {title}
                            {progress.done.includes(id) && <Check aria-label="Done" className="ml-auto size-4 shrink-0" />}
                        </button>
                    ))}
                </div>
                <div className="grid lg:grid-cols-2">
                    <ShaderCanvas
                        ref={canvas}
                        inPage
                        label={`A ${lesson.model} drawn with the code of this step`}
                        className="min-w-0 max-lg:aspect-14/9 max-lg:border-b lg:min-h-72 lg:border-r"
                        project={project}
                        inspecting={inspection.inspecting}
                        inspectTarget={inspection.target}
                        onStopInspecting={() => inspection.toggle(false)}
                        onDiagnostics={setDiagnostics}
                    />
                    <LessonCode
                        lesson={lesson}
                        language={language}
                        id={key}
                        code={code}
                        changed={key in progress.code}
                        onChange={(next) => progress.setCode(key, next)}
                        diagnostics={diagnostics}
                        inspection={inspection}
                        selection={selection}
                    >
                        <Button onClick={() => (index < steps.length - 1 ? select(steps[index + 1].id) : onFinish())}>{index < steps.length - 1 ? 'Next step' : 'Your turn'}</Button>
                    </LessonCode>
                </div>
            </div>
            <LookContext value={look}>
                <div className="flex max-w-[660px] flex-col gap-4 text-[17px] leading-[1.65]">{step.text}</div>
            </LookContext>
        </div>
    );
}
