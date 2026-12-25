import { Pause, Play } from 'lucide-react';
import { useEffect, useState } from 'react';
import { Button } from '@/components/ui/button';

/** A step longer than this is a tab that was in the background. */
const LONGEST_STEP = 0.1;

/** The seconds of a figure that moves. They only go on while it is on screen, and it starts still for who prefers it. */
export function useClock() {
    const [playing, setPlaying] = useState(() => !matchMedia('(prefers-reduced-motion: reduce)').matches);
    const [time, setTime] = useState(0);
    const [box, setBox] = useState<Element | null>(null);

    useEffect(() => {
        if (!box || !playing) return;
        let frame = 0;
        let last = 0;
        const tick = (now: number) => {
            const step = Math.min(LONGEST_STEP, (now - last) / 1000);
            last = now;
            setTime((time) => time + step);
            frame = requestAnimationFrame(tick);
        };
        const observer = new IntersectionObserver(([entry]) => {
            cancelAnimationFrame(frame);
            if (!entry.isIntersecting) return;
            last = performance.now();
            frame = requestAnimationFrame(tick);
        });
        observer.observe(box);
        return () => {
            observer.disconnect();
            cancelAnimationFrame(frame);
        };
    }, [box, playing]);

    return { time, setTime, playing, setPlaying, watch: setBox };
}

export type Clock = ReturnType<typeof useClock>;

export function PlayButton({ clock: { playing, setPlaying } }: { clock: Clock }) {
    return (
        <Button variant="outline" onClick={() => setPlaying(!playing)} className="min-w-20">
            {playing ? <Pause /> : <Play />} {playing ? 'Pause' : 'Play'}
        </Button>
    );
}
