import { CircleCheck } from 'lucide-react';
import { useState } from 'react';
import { Link } from 'react-router';
import { LessonRow } from '@/components/lesson-row';
import { Button } from '@/components/ui/button';
import { LESSONS, lessonPath } from '@/lessons';
import type { LessonInfo } from '@/lessons/info';
import { countDone } from '@/lessons/use-progress';

export function LearnPage() {
    return (
        <main className="mx-auto w-full max-w-7xl px-4 pt-11 pb-20 lg:px-10">
            <title>Learn - ShaderHub</title>
            <h1 className="mb-3.5 text-[clamp(32px,4vw,40px)] leading-[1.1] font-semibold tracking-[-0.025em]">Learn</h1>
            <p className="max-w-[660px] text-[17px] leading-[1.65]">
                Computer graphics from the beginning, with the theory of a book and things to touch on every page: figures that move, live code where you can see the value of each line, and exercises that check themselves.
            </p>
            <ol className="mt-4 divide-y">
                {LESSONS.map((lesson) => (
                    <li key={lesson.slug} className="py-10">
                        <LessonRow lesson={lesson}>
                            <LessonAction lesson={lesson} />
                        </LessonRow>
                    </li>
                ))}
            </ol>
        </main>
    );
}

function LessonAction({ lesson }: { lesson: LessonInfo }) {
    const [done] = useState(() => countDone(lesson));
    const total = lesson.parts.length;
    const finished = done === total;
    return (
        <div className="flex items-center gap-4">
            <Button asChild size="lg" variant={finished ? 'outline' : 'default'} className="px-3.5">
                <Link to={lessonPath(lesson)} aria-label={`${finished ? 'Open' : done ? 'Continue' : 'Start'} ${lesson.title}`}>
                    {finished ? 'Open again' : done ? 'Continue' : 'Start'}
                </Link>
            </Button>
            {finished ? (
                <span className="flex items-center gap-1.5 text-sm">
                    <CircleCheck className="size-4 text-success" /> Done
                </span>
            ) : (
                done > 0 && (
                    <span className="text-sm text-muted-foreground">
                        {done} of {total} done
                    </span>
                )
            )}
        </div>
    );
}
