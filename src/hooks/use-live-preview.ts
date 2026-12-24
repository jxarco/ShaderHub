import { useEffect, useRef, useState, type FocusEvent, type PointerEvent } from 'react';
import { getSettings } from '@/data/settings';

/** Long enough to cross a page full of cards without starting any. */
const DELAY = 150;

/** Stops the preview that is running: only one at a time, wherever it is. */
let stopRunning: (() => void) | null = null;

/** Whether a card should be running its shader: while the mouse rests on it, or the keyboard reaches it. */
export function useLivePreview() {
    const [active, setActive] = useState(false);
    const timer = useRef(0);

    const [{ start, stop }] = useState(() => {
        const stop = () => {
            clearTimeout(timer.current);
            if (stopRunning === stop) stopRunning = null;
            setActive(false);
        };
        const start = () => {
            clearTimeout(timer.current);
            if (!getSettings().previews || matchMedia('(prefers-reduced-motion: reduce)').matches) return;
            timer.current = window.setTimeout(() => {
                if (stopRunning !== stop) stopRunning?.();
                stopRunning = stop;
                setActive(true);
            }, DELAY);
        };
        return { start, stop };
    });
    useEffect(() => stop, [stop]);

    const handlers = {
        // A finger has nowhere to rest, and its tap opens the shader
        onPointerEnter: (event: PointerEvent) => event.pointerType === 'mouse' && start(),
        onPointerLeave: stop,
        onFocus: (event: FocusEvent) => event.target.matches(':focus-visible') && start(),
        onBlur: (event: FocusEvent) => event.currentTarget.contains(event.relatedTarget) || stop()
    };
    return { active, handlers };
}
