import { CircleCheck } from 'lucide-react';
import { useEffect, useRef, useState } from 'react';
import { Link } from 'react-router';
import { LessonRow } from '@/components/lesson-row';
import { GRID } from '@/components/shader-grid';
import { Soon } from '@/components/soon';
import { Button } from '@/components/ui/button';
import { useReadingChapter } from '@/docs/use-reading-chapter';
import { cn } from '@/lib/utils';
import { BLOCKS, LESSONS, lessonPath } from '@/lessons';
import type { LessonInfo } from '@/lessons/info';
import { countDone } from '@/lessons/use-progress';

interface Followed {
    lesson: LessonInfo;
    done: number;
    total: number;
}

const isFinished = ({ done, total }: Followed) => done === total;
const isStarted = (followed: Followed) => followed.done > 0 && !isFinished(followed);

const SECTIONS = [{ chapters: BLOCKS }];

/** All the lessons as a way with a beginning: where to go on, and then each block. */
export function LearnPage() {
    const [followed] = useState(() => LESSONS.map((lesson): Followed => ({ lesson, done: countDone(lesson), total: lesson.parts.length })));
    const next = followed.find(isStarted) ?? followed.find((lesson) => !isFinished(lesson));
    const blocks = BLOCKS.map((block) => ({ ...block, lessons: followed.filter(({ lesson }) => lesson.level === block.level) }));
    const reading = useReadingChapter(SECTIONS);

    // On a phone not all the blocks fit in the bar
    const bar = useRef<HTMLElement>(null);
    useEffect(() => {
        const box = bar.current!;
        const link = box.querySelector<HTMLElement>('[aria-current]');
        if (link) box.scrollLeft = link.offsetLeft - (box.clientWidth - link.offsetWidth) / 2;
    }, [reading]);

    return (
        <main className="mx-auto w-full max-w-7xl px-4 pt-11 pb-20 lg:px-10">
            <title>Learn - ShaderHub</title>
            <h1 className="mb-3.5 text-[clamp(32px,4vw,40px)] leading-[1.1] font-semibold tracking-[-0.025em]">Learn</h1>
            <p className="max-w-[660px] text-[17px] leading-[1.65]">
                Computer graphics from zero to pro, with the theory of a book and things to touch on every page. Each lesson only needs what the ones before it teach, so if you are new, follow the order.
            </p>
            {next && (
                <section aria-label="Where to go on" className="mt-9 rounded-2xl border bg-card p-5 sm:p-7">
                    <p className="mb-2 text-sm text-muted-foreground">{next.done ? 'Go on where you left it' : followed.some(isFinished) ? 'Your next lesson' : 'Start here'}</p>
                    <LessonRow lesson={next.lesson}>
                        <div className="flex items-center gap-4">
                            <Button asChild size="lg" className="px-3.5">
                                <Link to={lessonPath(next.lesson)}>{next.done ? 'Continue' : 'Start'}</Link>
                            </Button>
                            {next.done > 0 && (
                                <span className="text-sm text-muted-foreground">
                                    {next.done} of {next.total} parts done
                                </span>
                            )}
                        </div>
                    </LessonRow>
                </section>
            )}
            <nav ref={bar} aria-label="Blocks" className="sticky top-0 z-20 -mx-4 mt-8 overflow-x-auto border-b bg-background px-4 lg:-mx-10 lg:px-10">
                <ul className="flex gap-6">
                    {blocks.map(({ id, level, lessons }) => (
                        <li key={id}>
                            <Link
                                to={`#${id}`}
                                aria-current={id === reading ? 'location' : undefined}
                                className={cn(
                                    'flex items-center gap-1.5 border-b-2 py-3 text-sm whitespace-nowrap outline-none hover:text-foreground focus-visible:ring-3 focus-visible:ring-ring/50 focus-visible:ring-inset',
                                    id === reading ? 'border-foreground font-semibold' : 'border-transparent text-muted-foreground'
                                )}
                            >
                                {level}
                                {lessons.length > 0 && (
                                    <span className="font-mono text-xs font-normal text-muted-foreground tabular-nums">
                                        <span className="sr-only">Finished: </span>
                                        {lessons.filter(isFinished).length}/{lessons.length}
                                    </span>
                                )}
                            </Link>
                        </li>
                    ))}
                </ul>
            </nav>
            {blocks.map(({ id, level, text, lessons }) => (
                <section key={id} id={id} aria-labelledby={`${id}-title`} className="scroll-mt-12 pt-10">
                    <h2 id={`${id}-title`} className="mb-1.5 flex items-center gap-2.5 text-2xl font-semibold tracking-tight">
                        {level} {!lessons.length && <Soon />}
                    </h2>
                    <p className="max-w-[62ch] text-muted-foreground">{text}</p>
                    {lessons.length > 0 && (
                        <ol className={cn(GRID, 'mt-6')}>
                            {lessons.map((lesson, i) => (
                                <LessonCard key={lesson.lesson.slug} number={i + 1} followed={lesson} />
                            ))}
                        </ol>
                    )}
                </section>
            ))}
        </main>
    );
}

function LessonCard({ number, followed }: { number: number; followed: Followed }) {
    const { lesson, done, total } = followed;
    return (
        <li className="group relative flex min-w-0 flex-col">
            <div className="mb-3 overflow-hidden rounded-xl">
                <img src={lesson.images.at(-1)} alt="" loading="lazy" className="aspect-[8/5] w-full object-cover transition-transform duration-300 group-hover:scale-[1.03] motion-reduce:transition-none" />
            </div>
            <h3 className="mb-1 font-semibold">
                <span className="mr-1.5 font-mono text-sm font-normal text-muted-foreground tabular-nums">{number}</span>
                {/* The link covers the whole card */}
                <Link to={lessonPath(lesson)} className="outline-none before:absolute before:-inset-2 before:rounded-2xl hover:underline hover:underline-offset-4 focus-visible:before:ring-3 focus-visible:before:ring-ring/50">
                    {lesson.title}
                </Link>
            </h3>
            <p className="mb-2.5 text-sm leading-relaxed text-muted-foreground">{lesson.summary}</p>
            <p className="mt-auto flex items-center justify-between gap-3 text-xs text-muted-foreground">
                <span>{lesson.withoutCode ? 'Only figures' : 'With code'}</span>
                {isFinished(followed) ? (
                    <span className="flex items-center gap-1 text-foreground">
                        <CircleCheck className="size-4 text-success" /> Done
                    </span>
                ) : (
                    isStarted(followed) && (
                        <span className="flex items-center gap-2 tabular-nums">
                            <span aria-hidden className="h-1 w-16 overflow-hidden rounded-full bg-secondary">
                                <span className="block h-full rounded-full bg-foreground" style={{ width: `${(done / total) * 100}%` }} />
                            </span>
                            {done} of {total} done
                        </span>
                    )
                )}
            </p>
        </li>
    );
}
