import { useEffect, useRef } from 'react';

/** Always at the top of the window: how much of the lesson is behind you, and how much is left. */
export function ReadingBar() {
    const bar = useRef<HTMLDivElement>(null);
    useEffect(() => {
        let frame = 0;
        const update = () => {
            frame = 0;
            // The page can go away before this runs
            if (!bar.current) return;
            const length = document.documentElement.scrollHeight - innerHeight;
            const read = length > 0 ? Math.min(1, Math.max(0, scrollY / length)) : 1;
            bar.current.style.transform = `scaleX(${read})`;
        };
        const schedule = () => {
            frame ||= requestAnimationFrame(update);
        };
        schedule();
        // What opens or loads makes the lesson longer
        const resized = new ResizeObserver(schedule);
        resized.observe(document.body);
        addEventListener('scroll', schedule, { passive: true });
        addEventListener('resize', schedule);
        return () => {
            cancelAnimationFrame(frame);
            resized.disconnect();
            removeEventListener('scroll', schedule);
            removeEventListener('resize', schedule);
        };
    }, []);
    return (
        <div aria-hidden className="pointer-events-none fixed inset-x-0 top-0 z-30 h-1 bg-border">
            <div ref={bar} className="h-full origin-left bg-foreground" style={{ transform: 'scaleX(0)' }} />
        </div>
    );
}
