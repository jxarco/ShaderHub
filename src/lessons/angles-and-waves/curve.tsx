import { Label } from '../book/handle';

/** The box of a curve inside of a drawing: seconds or meters to the right, and values from -reach to reach. */
export interface Plot {
    left: number;
    right: number;
    middle: number;
    /** How much of the drawing is a value of 1. */
    unit: number;
    /** What fits from left to right. */
    span: number;
    /** How far up and down the box goes, in values. */
    reach: number;
}

export const TAU = Math.PI * 2;
export const plotX = ({ left, right, span }: Plot, t: number) => left + (t / span) * (right - left);
export const plotY = ({ middle, unit }: Plot, value: number) => middle - value * unit;

/** The points of a function, from 0 to the span. With jumps, it needs more of them. */
export function curveOf(plot: Plot, value: (t: number) => number, count = 160) {
    return Array.from({ length: count + 1 }, (_, i) => {
        const t = (i / count) * plot.span;
        return `${plotX(plot, t).toFixed(1)},${plotY(plot, value(t)).toFixed(1)}`;
    }).join(' ');
}

/** The lines at 1, 0 and -1. */
export function PlotFrame({ plot, low = -1, name }: { plot: Plot; low?: number; name?: string }) {
    const { left, right } = plot;
    const values = [1, 0, -1].filter((value) => value >= low);
    return (
        <g aria-hidden>
            {values.map((value) => (
                <g key={value}>
                    <line x1={left} y1={plotY(plot, value)} x2={right} y2={plotY(plot, value)} stroke={value ? 'var(--border)' : 'var(--input)'} strokeWidth={value ? 1 : 1.5} strokeDasharray={value ? '3 4' : undefined} />
                    <Label at={{ x: left - 9, y: plotY(plot, value) }} anchor="end">
                        {String(value)}
                    </Label>
                </g>
            ))}
            {name && (
                <Label at={{ x: right, y: plotY(plot, low) + 14 }} anchor="end">
                    {name}
                </Label>
            )}
        </g>
    );
}
