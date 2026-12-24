import { ArrowRight, Check } from 'lucide-react';
import { useRef, useState } from 'react';
import { Link, useParams } from 'react-router';
import { LanguageToggle } from '@/components/language-toggle';
import { Button } from '@/components/ui/button';
import { useLanguage } from '@/hooks/use-language';
import { LESSONS, lessonPath } from '@/lessons';
import type { Lesson } from '@/lessons/lesson';
import { LessonChallenge } from '@/lessons/lesson-challenge';
import { LessonSteps } from '@/lessons/lesson-steps';
import { useProgress } from '@/lessons/use-progress';
import { cn } from '@/lib/utils';
import { NoticePage } from './notice-page';

export function LessonPage() {
    const { slug } = useParams();
    const lesson = LESSONS.find((lesson) => lesson.slug === slug);
    if (!lesson) return <NoticePage title="Lesson not found" text="The address may be wrong, or the lesson may have moved." action={{ to: '/learn', label: 'Go to the lessons' }} />;
    return <LessonView key={lesson.slug} lesson={lesson} />;
}

function LessonView({ lesson }: { lesson: Lesson }) {
    const { steps, challenge } = lesson;
    const next = LESSONS[LESSONS.indexOf(lesson) + 1];
    const { language, setLanguage } = useLanguage();
    const progress = useProgress(lesson.slug);
    const { done, complete } = progress;
    // Comes back to where you left it
    const [stepId, setStepId] = useState(() => (steps.find(({ id }) => !done.includes(id)) ?? steps[0]).id);
    const stepsSection = useRef<HTMLElement>(null);
    const challengeSection = useRef<HTMLElement>(null);

    // A step is done once you move on from it
    const goTo = (id: string) => {
        const position = (stepId: string) => steps.findIndex((step) => step.id === stepId);
        if (position(id) > position(stepId)) complete(stepId);
        setStepId(id);
    };
    const showChallenge = () => challengeSection.current?.scrollIntoView({ behavior: 'smooth' });
    const finishSteps = () => {
        complete(stepId);
        showChallenge();
    };

    return (
        <main className="mx-auto flex w-full max-w-7xl items-start gap-16 px-4 pt-11 pb-20 lg:px-10">
            <title>{`${lesson.title} - ShaderHub`}</title>
            <nav aria-label="In this lesson" className="sticky top-6 w-52 shrink-0 text-sm max-lg:hidden">
                <p className="mb-2.5 text-muted-foreground">In this lesson</p>
                <ul>
                    {[...steps, challenge].map(({ id, title }) => (
                        <li key={id}>
                            <button
                                type="button"
                                aria-current={id === stepId ? 'step' : undefined}
                                onClick={() => {
                                    if (id === challenge.id) return showChallenge();
                                    goTo(id);
                                    stepsSection.current?.scrollIntoView({ behavior: 'smooth' });
                                }}
                                className={cn(
                                    'flex min-h-10 w-full items-center gap-2.5 rounded-md text-left outline-none hover:text-foreground focus-visible:ring-3 focus-visible:ring-ring/50',
                                    id !== stepId && 'text-muted-foreground'
                                )}
                            >
                                <span className={cn('grid size-4.5 shrink-0 place-items-center rounded-full', done.includes(id) ? 'bg-foreground text-background' : 'border-2 border-current')}>
                                    {done.includes(id) && <Check aria-label="Done" className="size-3" strokeWidth={3} />}
                                </span>
                                {title}
                            </button>
                        </li>
                    ))}
                </ul>
            </nav>
            <article className="flex min-w-0 flex-1 flex-col gap-9">
                <div className="max-w-[660px]">
                    <h1 className="mb-3.5 text-[clamp(32px,4vw,40px)] leading-[1.1] font-semibold tracking-[-0.025em]">{lesson.title}</h1>
                    <p className="mb-5 text-[17px] leading-[1.65]">{lesson.intro}</p>
                    <LanguageToggle language={language} onChange={setLanguage} />
                </div>
                <section ref={stepsSection} aria-label="Steps" className="scroll-mt-6">
                    <LessonSteps lesson={lesson} language={language} progress={progress} stepId={stepId} onStep={goTo} onFinish={finishSteps} />
                </section>
                <section ref={challengeSection} aria-label="Challenge" className="scroll-mt-6 border-t pt-9">
                    <LessonChallenge lesson={lesson} language={language} progress={progress} />
                </section>
                <nav aria-label="Lessons" className="flex flex-wrap items-center justify-between gap-4 border-t pt-7">
                    <Link to="/learn" className="text-sm text-muted-foreground underline underline-offset-4 hover:text-foreground">
                        All lessons
                    </Link>
                    {next && (
                        <Button asChild size="lg" variant="outline" className="px-3.5">
                            <Link to={lessonPath(next)}>
                                Next: {next.title} <ArrowRight />
                            </Link>
                        </Button>
                    )}
                </nav>
            </article>
        </main>
    );
}
