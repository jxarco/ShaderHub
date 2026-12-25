import { useEffect, useRef, useState, type ReactNode } from 'react';
import { Button } from '@/components/ui/button';
import { Arrow, Handle, Label, LIGHT, NORMAL, type Point } from '../book/handle';
import { OnOff } from '../book/on-off';
import { M, Readout } from '../book/text';

const CENTER = { x: 160, y: 145 };
/** What a length of 1 measures, the same in both drawings. */
const UNIT = 80;
const LENGTHS = { min: 0.25, max: 1.25 };
const RADIANS = Math.PI / 180;

/** An arrow, with its angle in degrees. */
interface Vector {
    angle: number;
    length: number;
}

const at = (angle: number, distance: number): Point => ({ x: CENTER.x + Math.cos(angle * RADIANS) * distance, y: CENTER.y - Math.sin(angle * RADIANS) * distance });
const clamp = (value: number, min: number, max: number) => Math.min(max, Math.max(min, value));
/** Between -180 and 180. */
const turn = (angle: number) => ((((angle + 180) % 360) + 360) % 360) - 180;
const show = (value: number) => (Math.abs(value) < 0.005 ? 0 : value).toFixed(2);

/** The plot next to it: the result for each angle from 0 to 180 degrees. */
const PLOT = { left: 38, right: 296, middle: CENTER.y };
const onPlot = (angle: number, scale: number): Point => ({ x: PLOT.left + (angle / 180) * (PLOT.right - PLOT.left), y: PLOT.middle - Math.cos(angle * RADIANS) * scale * UNIT });
const curve = (scale: number) => Array.from({ length: 61 }, (_, i) => onPlot(i * 3, scale)).map(({ x, y }) => `${x},${y}`).join(' ');

const PLACES = [
    { label: 'Same direction', angle: 0 },
    { label: '60°', angle: 60 },
    { label: 'Right angle', angle: 90 },
    { label: 'Opposite', angle: 180 }
];

function meaning(angle: number) {
    if (angle === 0) return 'They fully agree';
    if (angle < 90) return 'They partly agree';
    return angle === 90 ? 'Nothing in common' : 'They disagree';
}

/** Two arrows, how much of one goes along the other, and the two ways of getting to that number. */
export function DotFigure() {
    const [normal, setNormal] = useState<Vector>({ angle: 100, length: 1 });
    const [light, setLight] = useState<Vector>({ angle: 46, length: 1 });
    const [unit, setUnit] = useState(true);
    const { swing, stop } = useSwing();

    const between = turn(light.angle - normal.angle);
    const angle = Math.abs(between);
    const cosine = Math.cos(angle * RADIANS);
    const scale = normal.length * light.length;
    const dot = scale * cosine;
    const tip = { normal: at(normal.angle, normal.length * UNIT), light: at(light.angle, light.length * UNIT) };
    const foot = at(normal.angle, light.length * cosine * UNIT);
    const here = onPlot(angle, scale);
    const color = dot < -0.004 ? 'var(--destructive)' : 'var(--foreground)';
    const bright = 255 * clamp(dot, 0, 1);

    const drag = (set: typeof setNormal) => ({ x, y }: Point) => {
        stop();
        const [right, up] = [x - CENTER.x, CENTER.y - y];
        // Whole degrees, so a right angle can be found by hand
        set({ angle: Math.round(Math.atan2(up, right) / RADIANS), length: unit ? 1 : clamp(Math.hypot(right, up) / UNIT, LENGTHS.min, LENGTHS.max) });
    };
    const step = (set: typeof setNormal) => (direction: number) => {
        stop();
        set((vector) => ({ ...vector, angle: turn(vector.angle + direction * 3) }));
    };
    /** Keeps L on the side of N where it was. */
    const open = (to: number) => setLight((light) => ({ ...light, angle: turn(normal.angle + (between < 0 ? -to : to)) }));

    return (
        <>
            <div className="grid sm:grid-cols-2">
                <svg viewBox="0 0 320 290" className="block w-full">
                    <circle cx={CENTER.x} cy={CENTER.y} r={UNIT} fill="none" stroke="var(--border)" strokeWidth={1.5} />
                    <line x1={at(normal.angle, -125).x} y1={at(normal.angle, -125).y} x2={at(normal.angle, 125).x} y2={at(normal.angle, 125).y} stroke="var(--border)" strokeWidth={1.5} />
                    <Angle from={normal.angle} by={between} />
                    <line x1={tip.light.x} y1={tip.light.y} x2={foot.x} y2={foot.y} stroke="var(--muted-foreground)" strokeDasharray="3 4" strokeWidth={1.5} />
                    <line x1={CENTER.x} y1={CENTER.y} x2={foot.x} y2={foot.y} stroke={color} strokeWidth={9} strokeLinecap="round" opacity={0.45} />
                    <Arrow from={CENTER} to={at(normal.angle, normal.length * UNIT - 11)} color={NORMAL} />
                    <Arrow from={CENTER} to={at(light.angle, light.length * UNIT - 11)} color={LIGHT} />
                    <Label at={at(normal.angle, normal.length * UNIT + 24)} color={NORMAL}>
                        N
                    </Label>
                    <Label at={at(light.angle, light.length * UNIT + 24)} color={LIGHT}>
                        L
                    </Label>
                    <Handle label="Direction of N" text={`${Math.round(normal.angle)} degrees`} value={normal.angle} min={-180} max={180} at={tip.normal} color={NORMAL} onDrag={drag(setNormal)} onStep={step(setNormal)} />
                    <Handle label="Direction of L" text={`${Math.round(light.angle)} degrees`} value={light.angle} min={-180} max={180} at={tip.light} color={LIGHT} onDrag={drag(setLight)} onStep={step(setLight)} />
                </svg>
                <svg viewBox="0 0 320 290" className="block w-full max-sm:border-t sm:border-l">
                    <rect x={onPlot(90, 1).x} y={PLOT.middle - UNIT * 1.6} width={PLOT.right - onPlot(90, 1).x} height={UNIT * 3.2} fill="var(--secondary)" />
                    <line x1={PLOT.left} y1={PLOT.middle} x2={PLOT.right} y2={PLOT.middle} stroke="var(--input)" />
                    <line x1={PLOT.left} y1={PLOT.middle - UNIT * 1.6} x2={PLOT.left} y2={PLOT.middle + UNIT * 1.6} stroke="var(--input)" />
                    {[1, 0, -1].map((value) => (
                        <Label key={value} at={{ x: PLOT.left - 9, y: PLOT.middle - value * UNIT }} anchor="end">
                            {String(value)}
                        </Label>
                    ))}
                    {[0, 90, 180].map((degrees) => (
                        <Label key={degrees} at={{ x: onPlot(degrees, 1).x, y: 282 }}>{`${degrees}°`}</Label>
                    ))}
                    <Label at={{ x: (onPlot(90, 1).x + PLOT.right) / 2, y: PLOT.middle - UNIT * 1.6 + 16 }}>facing away</Label>
                    {!unit && <polyline points={curve(1)} fill="none" stroke="var(--input)" strokeWidth={2} strokeDasharray="4 4" />}
                    <polyline points={curve(scale)} fill="none" stroke="var(--foreground)" strokeWidth={2.5} strokeLinejoin="round" />
                    <line x1={here.x} y1={PLOT.middle} x2={here.x} y2={here.y} stroke={color} strokeWidth={9} strokeLinecap="round" opacity={0.45} />
                    <Handle
                        label="Angle between N and L"
                        text={`${Math.round(angle)} degrees, ${show(dot)}`}
                        value={angle}
                        min={0}
                        max={180}
                        at={here}
                        color={color}
                        onDrag={({ x }) => {
                            stop();
                            open(clamp(Math.round(((x - PLOT.left) / (PLOT.right - PLOT.left)) * 180), 0, 180));
                        }}
                        onStep={(direction) => {
                            stop();
                            open(clamp(angle + direction * 3, 0, 180));
                        }}
                    />
                </svg>
            </div>
            <div className="flex flex-wrap items-center gap-2 border-t px-5 py-3.5">
                {PLACES.map(({ label, angle: to }) => (
                    <Button key={label} variant="outline" onClick={() => swing(angle, to, open)}>
                        {label}
                    </Button>
                ))}
                <div className="sm:ml-auto">
                    <OnOff
                        on={unit}
                        onChange={(next) => {
                            setUnit(next);
                            if (!next) return setLight({ ...light, length: LENGTHS.max });
                            setNormal({ ...normal, length: 1 });
                            setLight({ ...light, length: 1 });
                        }}
                    >
                        Keep length 1
                    </OnOff>
                </div>
            </div>
            <dl className="grid gap-x-5 gap-y-3 border-t px-5 py-3.5 sm:grid-cols-2">
                <Way name="Formula 4, adding products" result={dot} color={color}>
                    <Two a={normal.length * Math.cos(normal.angle * RADIANS)} b={light.length * Math.cos(light.angle * RADIANS)} /> + <Two a={normal.length * Math.sin(normal.angle * RADIANS)} b={light.length * Math.sin(light.angle * RADIANS)} />
                </Way>
                <Way name="Formula 5, with the angle" result={dot} color={color}>
                    <Two a={normal.length} b={light.length} /> × {show(cosine)}
                </Way>
            </dl>
            <Readout
                items={[
                    { label: <>Angle between them, <M>{'\\theta'}</M></>, value: `${Math.round(angle)}°` },
                    { label: <M>{'\\N \\cdot \\L'}</M>, value: <span style={{ color }}>{show(dot)}</span>, note: meaning(Math.round(angle)) },
                    {
                        label: <M>{'\\max(\\N \\cdot \\L,\\ 0)'}</M>,
                        value: (
                            <span className="flex items-center gap-2">
                                {show(Math.max(dot, 0))}
                                <span aria-hidden className="h-4 w-10 rounded-sm border" style={{ backgroundColor: `rgb(${bright} ${bright} ${bright})` }} />
                            </span>
                        ),
                        note: dot > 1.004 ? 'More light than there is' : 'The light that arrives'
                    }
                ]}
            />
        </>
    );
}

/** One way of getting to the same number. */
const Way = ({ name, result, color, children }: { name: string; result: number; color: string; children: ReactNode }) => (
    <div>
        <dt className="text-xs text-muted-foreground">{name}</dt>
        <dd className="font-mono text-sm tabular-nums">
            {children} ={' '}
            <span className="font-semibold" style={{ color }}>
                {show(result)}
            </span>
        </dd>
    </div>
);

/** A number of N times a number of L. */
const Two = ({ a, b }: { a: number; b: number }) => (
    <span className="whitespace-nowrap">
        <span className="text-inspect">{show(a)}</span> × <span className="text-light">{show(b)}</span>
    </span>
);

/** The arc between both arrows, or the corner of a right angle. */
function Angle({ from, by }: { from: number; by: number }) {
    const size = Math.abs(by);
    if (size < 4) return null;
    const line = { fill: 'none', stroke: 'var(--foreground)', strokeWidth: 1.5 };
    if (Math.round(size) === 90) {
        const corner = [at(from, 18), at(from + by / 2, 18 * Math.SQRT2), at(from + by, 18)];
        return <polyline points={corner.map(({ x, y }) => `${x},${y}`).join(' ')} {...line} />;
    }
    const [start, end] = [at(from, 28), at(from + by, 28)];
    return (
        <>
            <path d={`M${start.x} ${start.y} A28 28 0 0 ${by > 0 ? 0 : 1} ${end.x} ${end.y}`} {...line} />
            {size > 24 && <Label at={at(from + by / 2, 42)}>θ</Label>}
        </>
    );
}

const SWING_TIME = 450;

/** Goes from one angle to another in a moment, so you see everything in between. */
function useSwing() {
    const frame = useRef(0);
    const stop = () => cancelAnimationFrame(frame.current);
    useEffect(() => () => cancelAnimationFrame(frame.current), []);
    const swing = (from: number, to: number, move: (angle: number) => void) => {
        stop();
        if (matchMedia('(prefers-reduced-motion: reduce)').matches) return move(to);
        const start = performance.now();
        const next = (now: number) => {
            const t = clamp((now - start) / SWING_TIME, 0, 1);
            move(from + (to - from) * (1 - (1 - t) ** 3));
            if (t < 1) frame.current = requestAnimationFrame(next);
        };
        frame.current = requestAnimationFrame(next);
    };
    return { swing, stop };
}
