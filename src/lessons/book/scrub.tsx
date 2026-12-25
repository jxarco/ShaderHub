import { createContext, use, useRef, type KeyboardEvent, type PointerEvent } from 'react';

/** Numbers of the code that also move from the text. */
export const ScrubContext = createContext<{ read: (name: string, i: number) => number | null; write: (name: string, i: number, value: number, step: number) => void }>({ read: () => null, write: () => {} });

interface Props {
    /** The name that has the number in the code. */
    name: string;
    /** Which one of its numbers. */
    i?: number;
    label?: string;
    min: number;
    max: number;
    step?: number;
}

/** How far the pointer goes, in pixels, from one end to the other. */
const TRAVEL = 260;

export function Scrub({ name, i = 0, label = name, min, max, step = 0.01 }: Props) {
    const { read, write } = use(ScrubContext);
    const value = read(name, i);
    const press = useRef<{ x: number; value: number } | null>(null);
    if (value === null) return <span className="font-mono text-[0.88em] text-muted-foreground">?</span>;

    const set = (next: number) => write(name, i, Math.min(max, Math.max(min, Math.round(next / step) * step)), step);
    const move = (event: PointerEvent) => {
        if (press.current) set(press.current.value + ((event.clientX - press.current.x) / TRAVEL) * (max - min));
    };
    const key = (event: KeyboardEvent) => {
        const direction = { ArrowRight: 1, ArrowUp: 1, ArrowLeft: -1, ArrowDown: -1 }[event.key];
        if (!direction) return;
        event.preventDefault();
        set(value + (direction * (max - min)) / 40);
    };
    return (
        <span
            role="slider"
            tabIndex={0}
            aria-label={label}
            aria-valuenow={value}
            aria-valuemin={min}
            aria-valuemax={max}
            title="Drag to change it"
            className="cursor-ew-resize touch-none rounded-[5px] border border-dashed border-light/60 px-1.5 py-0.5 font-mono text-[0.88em] font-medium text-light tabular-nums outline-none select-none hover:bg-light/10 focus-visible:ring-3 focus-visible:ring-ring/50"
            onPointerDown={(event) => {
                event.currentTarget.setPointerCapture(event.pointerId);
                press.current = { x: event.clientX, value };
            }}
            onPointerMove={move}
            onPointerUp={() => (press.current = null)}
            onPointerCancel={() => (press.current = null)}
            onKeyDown={key}
        >
            {value.toFixed(2)}
        </span>
    );
}
