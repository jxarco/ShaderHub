import { useEffect, useRef, useState, type ReactNode } from 'react';

/** Waits to be close to the window to show its content: browsers only allow a few canvases that draw at the same time. */
export function WhenNear({ className, children }: { className?: string; children: ReactNode }) {
    const box = useRef<HTMLDivElement>(null);
    const [near, setNear] = useState(false);
    useEffect(() => {
        if (near) return;
        const observer = new IntersectionObserver(([entry]) => entry.isIntersecting && setNear(true), { rootMargin: '600px 0px' });
        observer.observe(box.current!);
        return () => observer.disconnect();
    }, [near]);
    return (
        <div ref={box} className={className}>
            {near && children}
        </div>
    );
}
