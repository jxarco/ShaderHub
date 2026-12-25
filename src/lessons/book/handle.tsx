import { useState, type KeyboardEvent, type PointerEvent, type SVGProps } from 'react';

export interface Point {
    x: number;
    y: number;
}

/** A place of the page in the units of a drawing. */
function toDrawing(event: PointerEvent<SVGElement>): Point {
    const svg = event.currentTarget.ownerSVGElement!;
    const { x, y } = new DOMPoint(event.clientX, event.clientY).matrixTransform(svg.getScreenCTM()!.inverse());
    return { x, y };
}

interface Props {
    label: string;
    /** For screen readers, such as "45 degrees". */
    text: string;
    value: number;
    min: number;
    max: number;
    at: Point;
    color: string;
    /** For drawings with other units. */
    scale?: number;
    onDrag: (to: Point) => void;
    /** With the arrows of the keyboard: 1 or -1. */
    onStep?: (direction: number) => void;
    /** The same for what moves in two directions, to the right and up. */
    onNudge?: (right: number, up: number) => void;
}

const KEYS: Record<string, [number, number]> = { ArrowRight: [1, 0], ArrowUp: [0, 1], ArrowLeft: [-1, 0], ArrowDown: [0, -1] };

/** The part of a drawing that can be moved, with the pointer or with the keyboard. */
export function Handle({ label, text, value, min, max, at, color, scale = 1, onDrag, onStep, onNudge }: Props) {
    const [used, setUsed] = useState(false);
    const drag = (event: PointerEvent<SVGGElement>) => event.currentTarget.hasPointerCapture(event.pointerId) && onDrag(toDrawing(event));
    const press = (event: KeyboardEvent) => {
        const direction = KEYS[event.key];
        if (!direction) return;
        const [right, up] = direction;
        event.preventDefault();
        setUsed(true);
        onStep?.(right + up);
        onNudge?.(right, up);
    };
    return (
        <g
            role="slider"
            tabIndex={0}
            aria-label={label}
            aria-valuetext={text}
            aria-valuenow={Math.round(value)}
            aria-valuemin={min}
            aria-valuemax={max}
            transform={`translate(${at.x} ${at.y}) scale(${scale})`}
            className="group cursor-grab touch-none outline-none active:cursor-grabbing"
            onPointerDown={(event) => {
                event.currentTarget.setPointerCapture(event.pointerId);
                setUsed(true);
            }}
            onPointerMove={drag}
            onKeyDown={press}
        >
            <circle r={22} fill="transparent" />
            {/* It looks like a part of the drawing until something says that it moves */}
            {!used && <circle r={10} fill={color} opacity={0} className="group-data-seen/figure:animate-[handle-hint_1.6s_ease-out_0.4s_3] motion-reduce:animate-none!" />}
            <circle r={17} className="fill-current opacity-0 transition-opacity group-hover:opacity-20 group-focus-visible:opacity-35 group-active:opacity-30" style={{ color }} />
            <circle r={9} fill="var(--card)" stroke={color} strokeWidth={3} />
            <circle r={3.5} fill={color} />
        </g>
    );
}

/** An arrow between two points. */
export function Arrow({ from, to, color, width = 3, ...rest }: { from: Point; to: Point; color: string; width?: number } & Omit<SVGProps<SVGGElement>, 'from' | 'to' | 'color' | 'width'>) {
    const [dx, dy] = [to.x - from.x, to.y - from.y];
    const length = Math.hypot(dx, dy);
    if (length < 0.5) return null;
    const head = Math.min(length, 4 * width);
    const [ux, uy] = [dx / length, dy / length];
    const base = { x: to.x - ux * head, y: to.y - uy * head };
    const half = head * 0.42;
    return (
        <g {...rest}>
            <line x1={from.x} y1={from.y} x2={base.x} y2={base.y} stroke={color} strokeWidth={width} strokeLinecap="round" />
            <path d={`M${to.x} ${to.y} L${base.x - uy * half} ${base.y + ux * half} L${base.x + uy * half} ${base.y - ux * half} Z`} fill={color} />
        </g>
    );
}

/** The name of something in a drawing. */
export const Label = ({ at, color, children, anchor = 'middle' }: { at: Point; color?: string; children: string; anchor?: 'start' | 'middle' | 'end' }) => (
    <text x={at.x} y={at.y} textAnchor={anchor} dominantBaseline="central" className="pointer-events-none text-[13px] font-medium select-none" fill={color ?? 'var(--muted-foreground)'}>
        {children}
    </text>
);

export const NORMAL = 'var(--inspect)';
export const LIGHT = 'var(--light)';
/** Two vectors and what comes out of them, in the lessons where they are only a, b and c. */
export const [A, B, C] = ['var(--inspect)', 'var(--light)', 'var(--view)'];
