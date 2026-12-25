import { ArrowRight, Check } from 'lucide-react';
import type { ReactNode } from 'react';
import { Link } from 'react-router';
import { LanguageToggle } from '@/components/language-toggle';
import { Button } from '@/components/ui/button';
import type { Language } from '@/format/project';
import { cn } from '@/lib/utils';
import { LESSONS, lessonPath } from '..';
import type { LessonInfo } from '../info';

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
    const next = LESSONS[LESSONS.indexOf(info) + 1];
    return (
        <main className={cn('mx-auto flex w-full max-w-7xl items-start gap-16 px-4 pt-11 pb-20 lg:px-10', className)}>
            <title>{`${info.title} - ShaderHub`}</title>
            <nav aria-label="In this lesson" className="sticky top-6 max-h-[calc(100dvh-3rem)] w-52 shrink-0 overflow-y-auto text-sm max-lg:hidden">
                <p className="mb-2.5 text-muted-foreground">In this lesson</p>
                <ul>
                    {info.parts.map(({ id, title }) => (
                        <li key={id}>
                            <button
                                type="button"
                                aria-current={id === current ? 'step' : undefined}
                                onClick={() => onGo(id)}
                                className={cn(
                                    'flex min-h-9 w-full items-center gap-2.5 rounded-md py-1 text-left leading-snug outline-none hover:text-foreground focus-visible:ring-3 focus-visible:ring-ring/50 focus-visible:ring-inset',
                                    id !== current && 'text-muted-foreground'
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
                <div className="max-w-[680px]">
                    <p className="mb-1.5 text-sm text-muted-foreground">{info.level}</p>
                    <h1 className="mb-3.5 text-[clamp(32px,4vw,40px)] leading-[1.1] font-semibold tracking-[-0.025em]">{info.title}</h1>
                    <div className="mb-5 text-[17px] leading-[1.65]">{intro}</div>
                    <LanguageToggle language={language} onChange={onLanguage} />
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
