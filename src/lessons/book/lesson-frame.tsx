import { ArrowRight, Check } from 'lucide-react';
import type { ReactNode } from 'react';
import { Link } from 'react-router';
import { LanguageToggle } from '@/components/language-toggle';
import { Button } from '@/components/ui/button';
import type { Language } from '@/format/project';
import { cn } from '@/lib/utils';
import { blockPath, LESSONS, lessonPath } from '..';
import type { LessonInfo } from '../info';
import { ReadingBar } from './reading-bar';

interface Props {
    info: LessonInfo;
    intro: ReactNode;
    language: Language;
    onLanguage: (language: Language) => void;
    current: string | null;
    done: string[];
    onGo: (id: string) => void;
    children: ReactNode;
    className?: string;
}

/** What is around every lesson: its title, its index, and the way to the next one. */
export function LessonFrame({ info, intro, language, onLanguage, current, done, onGo, children, className }: Props) {
    // A hidden lesson is not in the list, so nothing comes after it
    const next = info.hidden ? undefined : LESSONS[LESSONS.indexOf(info) + 1];
    return (
        <main className={cn('mx-auto flex w-full max-w-7xl items-start gap-16 px-4 pt-11 pb-20 lg:px-10', className)}>
            <title>{`${info.title} - ShaderHub`}</title>
            <ReadingBar />
            <nav aria-label="In this lesson" className="sticky top-6 max-h-[calc(100dvh-3rem)] -ml-2 w-56 shrink-0 overflow-y-auto text-sm max-lg:hidden">
                <p className="mb-2.5 px-2 text-muted-foreground">In this lesson</p>
                <ul>
                    {info.parts.map(({ id, title }) => (
                        <li key={id}>
                            <button
                                type="button"
                                aria-current={id === current ? 'step' : undefined}
                                onClick={() => onGo(id)}
                                className={cn(
                                    'flex min-h-9 w-full items-center gap-2.5 rounded-md px-2 py-1.5 text-left leading-snug outline-none hover:text-foreground focus-visible:ring-3 focus-visible:ring-ring/50 focus-visible:ring-inset',
                                    id === current ? 'bg-secondary font-semibold' : 'text-muted-foreground'
                                )}
                            >
                                {/* Quiet, or the finished parts stand out more than the one you are in */}
                                <span className="grid size-4 shrink-0 place-items-center">
                                    {done.includes(id) ? <Check aria-label="Done" className="size-4" strokeWidth={2.5} /> : <span className="size-1.5 rounded-full bg-current opacity-50" />}
                                </span>
                                {/* The space of the bold text is always there, so the list does not move */}
                                <span className="grid min-w-0 flex-1">
                                    <span aria-hidden className="invisible col-start-1 row-start-1 font-semibold">
                                        {title}
                                    </span>
                                    <span className="col-start-1 row-start-1">{title}</span>
                                </span>
                            </button>
                        </li>
                    ))}
                </ul>
            </nav>
            <article className="flex min-w-0 flex-1 flex-col gap-9">
                <div className="max-w-[680px]">
                    <p className="mb-1.5 text-sm text-muted-foreground">
                        <Link to={blockPath(info)} className="rounded-sm underline-offset-4 outline-none hover:text-foreground hover:underline focus-visible:ring-3 focus-visible:ring-ring/50">
                            {info.level}
                        </Link>
                    </p>
                    <h1 className="mb-3.5 text-[clamp(32px,4vw,40px)] leading-[1.1] font-semibold tracking-[-0.025em]">{info.title}</h1>
                    <div className="mb-5 text-[17px] leading-[1.65]">{intro}</div>
                    {!info.withoutCode && <LanguageToggle language={language} onChange={onLanguage} />}
                </div>
                {children}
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
