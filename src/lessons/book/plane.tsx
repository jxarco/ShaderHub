import { Arrow, Handle, Label, type Point } from './handle';

/** Drawings with numbers: a grid where x grows to the right and y grows up, as in the formulas. */
export interface Plane {
    width: number;
    height: number;
    /** How much of the drawing is 1. */
    unit: number;
    /** Where the zero is in the drawing. */
    origin: Point;
}

export interface Vec2 {
    x: number;
    y: number;
}

export const place = ({ unit, origin }: Plane, { x, y }: Vec2): Point => ({ x: origin.x + x * unit, y: origin.y - y * unit });
export const read = ({ unit, origin }: Plane, { x, y }: Point): Vec2 => ({ x: (x - origin.x) / unit, y: (origin.y - y) / unit });

export const add = (a: Vec2, b: Vec2): Vec2 => ({ x: a.x + b.x, y: a.y + b.y });
export const minus = (a: Vec2, b: Vec2): Vec2 => ({ x: a.x - b.x, y: a.y - b.y });
export const times = (a: Vec2, by: number): Vec2 => ({ x: a.x * by, y: a.y * by });
export const lengthOf = ({ x, y }: Vec2) => Math.hypot(x, y);
export const dot2 = (a: Vec2, b: Vec2) => a.x * b.x + a.y * b.y;
/** Positive if b is to the left of a. */
export const cross2 = (a: Vec2, b: Vec2) => a.x * b.y - a.y * b.x;
export const towards = (angle: number): Vec2 => ({ x: Math.cos(angle), y: Math.sin(angle) });

export const clamp = (value: number, min: number, max: number) => Math.min(max, Math.max(min, value));
/** Without "-0.0". */
export const show = (value: number, digits = 1) => (Math.abs(value) < 0.5 * 10 ** -digits ? 0 : value).toFixed(digits);
export const pair = ({ x, y }: Vec2, digits = 1) => `(${show(x, digits)}, ${show(y, digits)})`;

/** The lines of a plane, with numbers on its axes or without them. */
export function Grid({ plane, axes = true, numbers = true }: { plane: Plane; axes?: boolean; numbers?: boolean }) {
    const { width, height, unit, origin } = plane;
    const [left, right] = [Math.ceil(-origin.x / unit), Math.floor((width - origin.x) / unit)];
    const [bottom, top] = [Math.ceil((origin.y - height) / unit), Math.floor(origin.y / unit)];
    const list = (from: number, to: number) => Array.from({ length: to - from + 1 }, (_, i) => from + i);
    const lines = list(left, right).map((x) => `M${origin.x + x * unit} 0V${height}`).join('') + list(bottom, top).map((y) => `M0 ${origin.y - y * unit}H${width}`).join('');
    // Far enough from the edge to be read
    const fits = (value: number, size: number) => value > 12 && value < size - 12;
    return (
        <g aria-hidden>
            <path d={lines} stroke="var(--border)" strokeWidth={1} opacity={0.7} />
            {axes && <path d={`M${origin.x} 0V${height}M0 ${origin.y}H${width}`} stroke="var(--muted-foreground)" strokeWidth={1.25} opacity={0.7} />}
            {axes &&
                numbers && [
                    ...list(left, right).map((x) => x !== 0 && fits(origin.x + x * unit, width) && <Tick key={`x${x}`} at={{ x: origin.x + x * unit, y: origin.y + 11 }} value={x} />),
                    ...list(bottom, top).map((y) => y !== 0 && fits(origin.y - y * unit, height) && <Tick key={`y${y}`} at={{ x: origin.x - 11, y: origin.y - y * unit }} value={y} />)
                ]}
        </g>
    );
}

const Tick = ({ at, value }: { at: Point; value: number }) => (
    <text x={at.x} y={at.y} textAnchor="middle" dominantBaseline="central" className="pointer-events-none text-[10px] select-none" fill="var(--muted-foreground)">
        {value}
    </text>
);

/** An arrow of the plane. With a handle on its tip, it leaves room for it. */
export function PlaneArrow({ plane, from = { x: 0, y: 0 }, to, color, width, held, name, dashed }: { plane: Plane; from?: Vec2; to: Vec2; color: string; width?: number; held?: boolean; name?: string; dashed?: boolean }) {
    const [start, end] = [place(plane, from), place(plane, to)];
    const length = Math.hypot(end.x - start.x, end.y - start.y);
    if (length < 1) return null;
    const [ux, uy] = [(end.x - start.x) / length, (end.y - start.y) / length];
    const cut = held ? Math.min(11, length) : 0;
    return (
        <>
            <Arrow from={start} to={{ x: end.x - ux * cut, y: end.y - uy * cut }} color={color} width={width} strokeDasharray={dashed ? '1 7' : undefined} />
            {/* On its left side, in the middle, where nothing else is */}
            {name && (
                <Label at={{ x: (start.x + end.x) / 2 + uy * 15, y: (start.y + end.y) / 2 - ux * 15 }} color={color}>
                    {name}
                </Label>
            )}
        </>
    );
}

interface GripProps {
    plane: Plane;
    label: string;
    at: Vec2;
    color: string;
    onMove: (to: Vec2) => void;
    /** It jumps from one of these to the next, so the numbers are easy to follow. */
    snap?: number;
    min?: Vec2;
    max?: Vec2;
}

/** A point of the plane that can be moved. */
export function Grip({ plane, label, at, color, onMove, snap = 0.5, min, max }: GripProps) {
    const edge = 14 / plane.unit;
    const [low, high] = [read(plane, { x: 0, y: plane.height }), read(plane, { x: plane.width, y: 0 })];
    const move = ({ x, y }: Vec2) => {
        const round = (value: number) => Math.round(value / snap) * snap;
        onMove({ x: round(clamp(x, min?.x ?? low.x + edge, max?.x ?? high.x - edge)), y: round(clamp(y, min?.y ?? low.y + edge, max?.y ?? high.y - edge)) });
    };
    return <Handle label={label} text={`x ${show(at.x)}, y ${show(at.y)}`} value={at.x} min={Math.floor(low.x)} max={Math.ceil(high.x)} at={place(plane, at)} color={color} onDrag={(to) => move(read(plane, to))} onNudge={(right, up) => move({ x: at.x + right * snap, y: at.y + up * snap })} />;
}
