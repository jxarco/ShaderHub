import { useEffect, useMemo, useState } from 'react';
import { useLocation } from 'react-router';
import { readingChapter } from './contents';

/** Everything that can start scrolling by hand, the scroll bar included. */
const MOVES = ['wheel', 'touchmove', 'keydown', 'pointerdown'] as const;

/** The chapter on screen. One opened by its link stays current until the page moves away from it. */
export function useReadingChapter(sections: { chapters: { id: string }[] }[]): string | null {
    const ids = useMemo(() => sections.flatMap(({ chapters }) => chapters.map(({ id }) => id)), [sections]);
    const [current, setCurrent] = useState<string | null>(ids[0] ?? null);
    const { hash, key } = useLocation();

    useEffect(() => {
        let linked: string | null = decodeURIComponent(hash.slice(1));
        let frame = 0;
        const update = () => {
            frame = 0;
            const tops = ids.flatMap((id) => {
                const top = document.getElementById(id)?.getBoundingClientRect().top;
                return top === undefined ? [] : [{ id, top }];
            });
            const target = tops.find(({ id }) => id === linked);
            // Short chapters near the end never get to the top of the window
            const visible = target && target.top > -8 && target.top < innerHeight * 0.9;
            const { scrollHeight } = document.documentElement;
            setCurrent(visible ? target.id : readingChapter(tops, innerHeight, scrollHeight - innerHeight - scrollY));
        };
        const schedule = () => {
            frame ||= requestAnimationFrame(update);
        };
        // Scrolling by hand is reading on, even while the linked chapter is still on screen
        const release = () => {
            linked = null;
            schedule();
        };

        schedule();
        // The page can also move without scrolling: other code samples, or a narrower window
        const resized = new ResizeObserver(schedule);
        resized.observe(document.body);
        addEventListener('scroll', schedule, { passive: true });
        MOVES.forEach((type) => addEventListener(type, release, { passive: true }));
        return () => {
            cancelAnimationFrame(frame);
            resized.disconnect();
            removeEventListener('scroll', schedule);
            MOVES.forEach((type) => removeEventListener(type, release));
        };
    }, [ids, hash, key]);

    return current;
}
