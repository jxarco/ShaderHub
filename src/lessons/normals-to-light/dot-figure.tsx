import { useState } from 'react';
import { Arrow, Handle, Label, LIGHT, NORMAL, type Point } from '../book/handle';
import { M, Readout } from '../book/text';

const CENTER = { x: 160, y: 140 };
const RADIUS = 100;
const DEGREES = 180 / Math.PI;

const at = (angle: number, distance = RADIUS): Point => ({ x: CENTER.x + Math.cos(angle) * distance, y: CENTER.y - Math.sin(angle) * distance });
const angleOf = ({ x, y }: Point) => Math.atan2(CENTER.y - y, x - CENTER.x);

/** The plot next to it: the cosine from 0 to 180 degrees. */
const PLOT = { left: 38, right: 296, middle: 140, height: 92 };
const onPlot = (angle: number): Point => ({ x: PLOT.left + (angle / Math.PI) * (PLOT.right - PLOT.left), y: PLOT.middle - Math.cos(angle) * PLOT.height });
const CURVE = Array.from({ length: 61 }, (_, i) => onPlot((i / 60) * Math.PI)).map(({ x, y }) => `${x},${y}`).join(' ');

/** Two arrows of length 1, and how much of one goes along the other. */
export function DotFigure() {
    const [normal, setNormal] = useState(1.75);
    const [light, setLight] = useState(0.8);
    const dot = Math.cos(normal - light);
    const angle = Math.acos(Math.min(1, Math.max(-1, dot)));
    const foot = at(normal, RADIUS * dot);
    const here = onPlot(angle);
    const color = dot < 0 ? 'var(--destructive)' : 'var(--foreground)';

    return (
        <>
            <div className="grid sm:grid-cols-2">
                <svg viewBox="0 0 320 280" className="block w-full">
                    <circle cx={CENTER.x} cy={CENTER.y} r={RADIUS} fill="none" stroke="var(--border)" strokeWidth={1.5} />
                    <line x1={at(light).x} y1={at(light).y} x2={foot.x} y2={foot.y} stroke="var(--muted-foreground)" strokeDasharray="3 4" strokeWidth={1.5} />
                    <Arrow from={CENTER} to={at(normal, RADIUS - 8)} color={NORMAL} />
                    <Arrow from={CENTER} to={at(light, RADIUS - 8)} color={LIGHT} />
                    <line x1={CENTER.x} y1={CENTER.y} x2={foot.x} y2={foot.y} stroke={color} strokeWidth={7} strokeLinecap="round" opacity={0.55} />
                    <Label at={at(normal, RADIUS + 20)} color={NORMAL}>
                        N
                    </Label>
                    <Label at={at(light, RADIUS + 20)} color={LIGHT}>
                        L
                    </Label>
                    <Handle label="Direction of N" text={`${Math.round(normal * DEGREES)} degrees`} value={normal * DEGREES} min={-180} max={180} at={at(normal)} color={NORMAL} onDrag={(to) => setNormal(angleOf(to))} onStep={(step) => setNormal(normal + step * 0.05)} />
                    <Handle label="Direction of L" text={`${Math.round(light * DEGREES)} degrees`} value={light * DEGREES} min={-180} max={180} at={at(light)} color={LIGHT} onDrag={(to) => setLight(angleOf(to))} onStep={(step) => setLight(light + step * 0.05)} />
                </svg>
                <svg viewBox="0 0 320 280" className="block w-full max-sm:border-t sm:border-l" role="img" aria-label="The cosine of the angle, from 1 at 0 degrees to -1 at 180">
                    <rect x={onPlot(Math.PI / 2).x} y={PLOT.middle - PLOT.height} width={PLOT.right - onPlot(Math.PI / 2).x} height={PLOT.height * 2} fill="var(--secondary)" />
                    <line x1={PLOT.left} y1={PLOT.middle} x2={PLOT.right} y2={PLOT.middle} stroke="var(--input)" />
                    <line x1={PLOT.left} y1={PLOT.middle - PLOT.height} x2={PLOT.left} y2={PLOT.middle + PLOT.height} stroke="var(--input)" />
                    {[1, 0, -1].map((value) => (
                        <Label key={value} at={{ x: PLOT.left - 9, y: PLOT.middle - value * PLOT.height }} anchor="end">
                            {String(value)}
                        </Label>
                    ))}
                    {[0, 90, 180].map((degrees) => (
                        <Label key={degrees} at={{ x: onPlot(degrees / DEGREES).x, y: PLOT.middle + PLOT.height + 18 }}>{`${degrees}°`}</Label>
                    ))}
                    <Label at={{ x: (onPlot(Math.PI / 2).x + PLOT.right) / 2, y: PLOT.middle - PLOT.height + 16 }}>facing away</Label>
                    <polyline points={CURVE} fill="none" stroke="var(--foreground)" strokeWidth={2.5} strokeLinejoin="round" />
                    <line x1={here.x} y1={PLOT.middle} x2={here.x} y2={here.y} stroke={color} strokeWidth={7} strokeLinecap="round" opacity={0.55} />
                    <circle cx={here.x} cy={here.y} r={6} fill={color} stroke="var(--card)" strokeWidth={2} />
                </svg>
            </div>
            <Readout
                items={[
                    { label: <>Angle between them, <M>{'\\theta'}</M></>, value: `${Math.round(angle * DEGREES)}°` },
                    { label: <M>{'\\N \\cdot \\L'}</M>, value: <span style={{ color }}>{(Math.abs(dot) < 0.005 ? 0 : dot).toFixed(2)}</span> },
                    {
                        label: <M>{'\\max(\\N \\cdot \\L,\\ 0)'}</M>,
                        value: (
                            <span className="flex items-center gap-2">
                                {Math.max(dot, 0).toFixed(2)}
                                <span aria-hidden className="h-4 w-10 rounded-sm border" style={{ backgroundColor: `rgb(${255 * Math.max(dot, 0)} ${255 * Math.max(dot, 0)} ${255 * Math.max(dot, 0)})` }} />
                            </span>
                        )
                    }
                ]}
            />
        </>
    );
}
