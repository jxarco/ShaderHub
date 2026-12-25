import { useEffect, useMemo, useRef, type ComponentType, type ReactNode } from 'react';
import { DocsLanguage } from '@/docs/blocks';
import { useReadingChapter } from '@/docs/use-reading-chapter';
import { useLanguage } from '@/hooks/use-language';
import type { LessonInfo } from '../info';
import { useProgress } from '../use-progress';
import { BookContext } from './context';
import { LessonFrame } from './lesson-frame';

export interface BookPart {
    Body: ComponentType;
    /** It has something to do, and says by itself when it is done. The rest only need to be read. */
    active?: true;
}

interface Props {
    info: LessonInfo;
    intro: ReactNode;
    /** By the id of each part. */
    parts: Record<string, BookPart>;
}

/** A lesson that reads like a chapter of a book, with things to touch in between. */
export function BookLesson({ info, intro, parts }: Props) {
    const { language, setLanguage } = useLanguage();
    const progress = useProgress(info.slug);
    const book = useMemo(() => ({ info, language, setLanguage, progress }), [info, language, setLanguage, progress]);
    const reading = useReadingChapter(useMemo(() => [{ chapters: info.parts }], [info]));

    // The lesson can arrive after the router looked for the part of the address. Coming back to it, the page is already in its place
    useEffect(() => {
        const part = document.getElementById(decodeURIComponent(location.hash.slice(1)));
        if (part && !scrollY) part.scrollIntoView();
    }, []);

    return (
        <BookContext value={book}>
            <DocsLanguage value={book}>
                <LessonFrame
                    info={info}
                    intro={intro}
                    language={language}
                    onLanguage={setLanguage}
                    current={reading}
                    done={progress.done}
                    onGo={(id) => document.getElementById(id)?.scrollIntoView({ behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth' })}
                    className="max-w-[1440px] lg:gap-14"
                >
                    {info.parts.map(({ id, title }) => {
                        const { Body, active } = parts[id];
                        return (
                            <section key={id} id={id} aria-labelledby={`${id}-title`} className="flex scroll-mt-6 flex-col gap-5 border-t pt-9">
                                <h2 id={`${id}-title`} className="text-[26px] leading-tight font-semibold tracking-tight">
                                    {title}
                                </h2>
                                <Body />
                                {!active && <End onReached={() => progress.complete(id)} />}
                            </section>
                        );
                    })}
                </LessonFrame>
            </DocsLanguage>
        </BookContext>
    );
}

/** How long the end of a part has to be in sight to count as read, and not as something on the way. */
const READ_TIME = 900;

function End({ onReached }: { onReached: () => void }) {
    const line = useRef<HTMLDivElement>(null);
    const reached = useRef(onReached);
    useEffect(() => {
        reached.current = onReached;
    });
    useEffect(() => {
        let timer = 0;
        const observer = new IntersectionObserver(([entry]) => {
            clearTimeout(timer);
            if (entry.isIntersecting) timer = window.setTimeout(() => reached.current(), READ_TIME);
        });
        observer.observe(line.current!);
        return () => {
            clearTimeout(timer);
            observer.disconnect();
        };
    }, []);
    return <div ref={line} aria-hidden className="h-px" />;
}
