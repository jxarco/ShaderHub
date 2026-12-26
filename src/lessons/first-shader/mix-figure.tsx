import { useState } from 'react';
import { cn } from '@/lib/utils';
import { Handle, Label } from '../book/handle';
import { clamp, show } from '../book/plane';
import { M, Readout } from '../book/text';

type Color = [number, number, number];

const COLORS: { name: string; color: Color }[] = [
    { name: 'Orange', color: [1, 0.45, 0.12] },
    { name: 'Navy', color: [0.06, 0.08, 0.32] },
    { name: 'White', color: [1, 1, 1] },
    { name: 'Green', color: [0.1, 0.7, 0.35] },
    { name: 'Pink', color: [0.95, 0.3, 0.55] },
    { name: 'Black', color: [0, 0, 0] }
];
const LIGHTS = ['#e5484d', '#30a46c', '#3e7bfa'];
const css = (color: Color) => `rgb(${color.map((value) => Math.round(value * 255)).join(' ')})`;
const mix = (a: Color, b: Color, t: number) => a.map((value, i) => value * (1 - t) + b[i] * t) as Color;

const PLOT = { left: 40, right: 456, top: 84, bottom: 214 };
const plotX = (t: number) => PLOT.left + t * (PLOT.right - PLOT.left);
const plotY = (value: number) => PLOT.bottom - value * (PLOT.bottom - PLOT.top);

/** Two colors and everything in between: three straight lines, one for each light. */
export function MixFigure() {
    const [[from, to], setEnds] = useState([0, 1]);
    const [t, setT] = useState(0.35);
    const [a, b] = [COLORS[from].color, COLORS[to].color];
    const color = mix(a, b, t);
    const move = (next: number) => setT(clamp(Math.round(next * 100) / 100, 0, 1));

    return (
        <>
            <svg viewBox="0 0 480 240" className="block w-full border-t">
                <defs>
                    <linearGradient id="mix-ends">
                        <stop offset="0" stopColor={css(a)} />
                        <stop offset="1" stopColor={css(b)} />
                    </linearGradient>
                </defs>
                <rect x={PLOT.left} y={18} width={PLOT.right - PLOT.left} height={46} rx={6} fill="url(#mix-ends)" stroke="var(--border)" />
                {[0, 1].map((value) => (
                    <g key={value}>
                        <line x1={PLOT.left} y1={plotY(value)} x2={PLOT.right} y2={plotY(value)} stroke={value ? 'var(--border)' : 'var(--input)'} strokeDasharray={value ? '3 4' : undefined} />
                        <Label at={{ x: PLOT.left - 9, y: plotY(value) }} anchor="end">
                            {String(value)}
                        </Label>
                        <Label at={{ x: plotX(value), y: PLOT.bottom + 15 }}>{`t = ${value}`}</Label>
                    </g>
                ))}
                <line x1={plotX(t)} y1={41} x2={plotX(t)} y2={PLOT.bottom} stroke="var(--muted-foreground)" strokeDasharray="3 4" strokeWidth={1.5} />
                {LIGHTS.map((light, i) => (
                    <g key={light}>
                        <line x1={plotX(0)} y1={plotY(a[i])} x2={plotX(1)} y2={plotY(b[i])} stroke={light} strokeWidth={3} strokeLinecap="round" />
                        <circle cx={plotX(t)} cy={plotY(color[i])} r={5} fill={light} stroke="var(--card)" strokeWidth={1.5} />
                    </g>
                ))}
                <Handle label="Between both colors" text={show(t, 2)} value={t * 100} min={0} max={100} at={{ x: plotX(t), y: 41 }} color="var(--foreground)" onDrag={({ x }) => move((x - PLOT.left) / (PLOT.right - PLOT.left))} onStep={(direction) => move(t + direction * 0.05)} />
            </svg>
            <div className="grid gap-x-8 gap-y-3 border-t px-5 py-3.5 text-sm sm:grid-cols-2">
                {[from, to].map((chosen, end) => (
                    <div key={end} role="group" aria-label={end ? 'Color b' : 'Color a'} className="flex items-center gap-3">
                        <span className="w-6">
                            <M>{end ? 'b' : 'a'}</M>
                        </span>
                        {COLORS.map(({ name, color }, i) => (
                            <button
                                key={name}
                                type="button"
                                aria-label={name}
                                aria-pressed={i === chosen}
                                onClick={() => setEnds(end ? [from, i] : [i, to])}
                                style={{ backgroundColor: css(color) }}
                                className={cn('size-7 rounded-md border outline-none focus-visible:ring-3 focus-visible:ring-ring/50', i === chosen && 'ring-2 ring-foreground ring-offset-2 ring-offset-card')}
                            />
                        ))}
                    </div>
                ))}
            </div>
            <Readout
                items={[
                    { label: 'Red', value: <span style={{ color: LIGHTS[0] }}>{show(color[0], 2)}</span>, note: `${show(a[0], 2)} × ${show(1 - t, 2)} + ${show(b[0], 2)} × ${show(t, 2)}` },
                    { label: 'Green', value: <span style={{ color: LIGHTS[1] }}>{show(color[1], 2)}</span>, note: `${show(a[1], 2)} × ${show(1 - t, 2)} + ${show(b[1], 2)} × ${show(t, 2)}` },
                    { label: 'Blue', value: <span style={{ color: LIGHTS[2] }}>{show(color[2], 2)}</span>, note: `${show(a[2], 2)} × ${show(1 - t, 2)} + ${show(b[2], 2)} × ${show(t, 2)}` },
                    { label: 'The mix', value: <span aria-hidden className="block h-6 w-16 rounded-md border" style={{ backgroundColor: css(color) }} /> }
                ]}
            />
        </>
    );
}
