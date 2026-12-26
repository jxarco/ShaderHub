import { useMemo, useState } from 'react';
import { Choice } from '../book/choice';
import { Control, Controls } from '../book/control';
import { C, Handle, Label } from '../book/handle';
import { OnOff } from '../book/on-off';
import { clamp, show } from '../book/plane';
import { M, Readout } from '../book/text';

export interface CurveFunction {
    name: string;
    /** In LaTeX, with x for what goes in. */
    formula: (x: string, settings: number[]) => string;
    value: (x: number, settings: number[]) => number;
    settings?: { name: string; start: number; min: number; max: number; step: number }[];
    text: string;
}

const PLOT = { left: 40, right: 460, bottom: 196, unit: 150 };
const STRIP = { top: 222, height: 44 };
const COLUMNS = 210;
const REPEATS = 4;
const plotX = (x: number) => PLOT.left + x * (PLOT.right - PLOT.left);
/** What goes out of the drawing stays at its border. */
const plotY = (value: number) => PLOT.bottom - clamp(value, -0.12, 1.2) * PLOT.unit;
const fract = (value: number) => value - Math.floor(value);

/** A function in its two forms at the same time: as a curve, and as what is seen in the picture. */
export function CurveFigure({ functions, start = 0, repeat }: { functions: CurveFunction[]; start?: number; /** Offers to put it in bands. */ repeat?: boolean }) {
    const [chosen, setChosen] = useState(start);
    const [settings, setSettings] = useState(() => functions.map(({ settings = [] }) => settings.map(({ start }) => start)));
    const [repeated, setRepeated] = useState(false);
    const [at, setAt] = useState(0.3);
    const { formula, value, settings: controls = [], text } = functions[chosen];
    const current = settings[chosen];
    const entering = (x: number) => (repeated ? fract(x * REPEATS) : x);
    const result = value(entering(at), current);
    const move = (to: number) => setAt(clamp(Math.round(to * 200) / 200, 0, 1));

    const drawing = useMemo(() => {
        const input = (x: number) => (repeated ? fract(x * REPEATS) : x);
        const points = Array.from({ length: 841 }, (_, i) => `${plotX(i / 840).toFixed(1)},${plotY(value(input(Math.min(i / 840, 0.99999)), current)).toFixed(1)}`).join(' ');
        const width = (PLOT.right - PLOT.left) / COLUMNS;
        return (
            <>
                <g shapeRendering="crispEdges">
                    {Array.from({ length: COLUMNS }, (_, i) => {
                        const gray = Math.round(clamp(value(input((i + 0.5) / COLUMNS), current), 0, 1) * 255);
                        return <rect key={i} x={PLOT.left + i * width} y={STRIP.top} width={width + 0.5} height={STRIP.height} fill={`rgb(${gray} ${gray} ${gray})`} />;
                    })}
                </g>
                <polyline points={points} fill="none" stroke={C} strokeWidth={3} strokeLinejoin="round" />
            </>
        );
    }, [value, current, repeated]);

    return (
        <>
            <svg viewBox="0 0 480 282" className="block w-full border-t">
                {[0, 1].map((level) => (
                    <g key={level}>
                        <line x1={PLOT.left} y1={plotY(level)} x2={PLOT.right} y2={plotY(level)} stroke={level ? 'var(--border)' : 'var(--input)'} strokeWidth={level ? 1 : 1.5} strokeDasharray={level ? '3 4' : undefined} />
                        <Label at={{ x: PLOT.left - 9, y: plotY(level) }} anchor="end">
                            {String(level)}
                        </Label>
                    </g>
                ))}
                {drawing}
                <rect x={PLOT.left} y={STRIP.top} width={PLOT.right - PLOT.left} height={STRIP.height} fill="none" stroke="var(--input)" />
                <line x1={plotX(at)} y1={plotY(result)} x2={plotX(at)} y2={STRIP.top + STRIP.height} stroke="var(--muted-foreground)" strokeWidth={1.5} strokeDasharray="3 4" />
                <circle cx={plotX(at)} cy={STRIP.top + STRIP.height / 2} r={5} fill={C} stroke="#ffffff" strokeWidth={2} />
                <Handle label="What goes in, x" text={`${show(at, 2)} gives ${show(result, 2)}`} value={at * 100} min={0} max={100} at={{ x: plotX(at), y: plotY(result) }} color={C} onDrag={({ x }) => move((x - PLOT.left) / (PLOT.right - PLOT.left))} onStep={(direction) => move(at + direction * 0.02)} />
            </svg>
            <Controls>
                <Choice label="Function" options={functions.map(({ name }, i) => ({ value: i, name }))} value={chosen} onChange={setChosen} />
                {repeat && (
                    <OnOff on={repeated} onChange={setRepeated}>
                        Repeat it {REPEATS} times
                    </OnOff>
                )}
                {controls.map(({ name, min, max, step }, i) => (
                    <Control key={`${chosen}${name}`} name={name} label={name} value={current[i]} text={show(current[i], step < 1 ? 2 : 0)} min={min} max={max} step={step} onChange={(to) => setSettings(settings.map((list, j) => (j === chosen ? list.map((old, k) => (k === i ? to : old)) : list)))} />
                ))}
            </Controls>
            {/* On a row of its own: some are long */}
            <p className="overflow-x-auto border-t px-5 pt-3.5 pb-1">
                <M>{formula(repeated ? `\\operatorname{fract}(${REPEATS}x)` : 'x', current)}</M>
            </p>
            <Readout
                className="border-t-0 pt-1.5"
                items={[
                    { label: <>At <M>{`x = ${show(at, 2)}`}</M></>, value: <span style={{ color: C }}>{show(result, 2)}</span>, note: result > 1 ? 'Over 1 it is all white' : result < 0 ? 'Under 0 it is all black' : undefined },
                    { label: 'What it does', value: <span className="font-sans text-sm font-normal">{text}</span> }
                ]}
            />
        </>
    );
}
