import type { ReactNode } from 'react';
import type { Lesson } from '@/lessons/lesson';

/** A lesson in short: what it is about, and what you will see in it. */
export function LessonRow({ lesson, lead, children }: { lesson: Lesson; lead?: ReactNode; children: ReactNode }) {
    return (
        <div className="flex flex-wrap items-center gap-x-14 gap-y-7">
            <div className="flex-[1_1_300px]">
                <h2 className="mb-2.5 text-[28px] leading-tight font-semibold tracking-tight">{lesson.title}</h2>
                <p className="mb-5 max-w-[46ch] text-base">
                    {lead} {lesson.summary}
                </p>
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
