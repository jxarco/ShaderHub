import { Check } from 'lucide-react';
import type { ReactNode } from 'react';
import type { LessonInfo } from '@/lessons/info';

/** A lesson in short: what it is about, and what you will see in it. */
export function LessonRow({ lesson, lead, children }: { lesson: LessonInfo; lead?: ReactNode; children: ReactNode }) {
    return (
        <div className="flex flex-wrap items-center gap-x-14 gap-y-7">
            <div className="flex-[1_1_300px]">
                <h2 className="mb-2.5 text-[28px] leading-tight font-semibold tracking-tight">{lesson.title}</h2>
                <p className="mb-3 max-w-[46ch] text-base">
                    {lead} {lesson.summary}
                </p>
                <ul aria-label="What you will learn" className="mb-5 grid max-w-[46ch] gap-1 text-sm text-muted-foreground">
                    {lesson.goals.map((goal) => (
                        <li key={goal} className="flex gap-2">
                            <Check aria-hidden className="mt-0.5 size-4 shrink-0" /> {goal}
                        </li>
                    ))}
                </ul>
                {children}
            </div>
            <div className="grid min-w-0 flex-[2_1_min(480px,100%)] grid-cols-4 gap-2.5">
                {lesson.images.map((image) => (
                    <img key={image} src={image} alt="" loading="lazy" className="aspect-square w-full rounded-xl object-cover" />
                ))}
            </div>
        </div>
    );
}
