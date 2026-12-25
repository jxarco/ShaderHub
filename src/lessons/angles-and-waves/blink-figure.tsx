import { useMemo, useState } from 'react';
import { cn } from '@/lib/utils';
import { PlayButton, useClock } from '../book/clock';
import { Controls } from '../book/control';
import { C } from '../book/handle';
import { clamp, show } from '../book/plane';
import { M, Readout } from '../book/text';
import { FlatCar } from '../car/flat-car';
import { curveOf, PlotFrame, plotX, plotY, TAU, type Plot } from './curve';

const PLOT: Plot = { left: 252, right: 466, middle: 110, unit: 62, span: 4, reach: 1 };
const SPEED = 0.5;

const SHAPES: { name: string; formula: string; value: (t: number) => number; text: string }[] = [
    { name: 'As it is', formula: '\\sin(t)', value: (t) => Math.sin(TAU * t), text: 'Half of the time it is negative, and there is no light below zero.' },
    { name: 'Breathing', formula: '0.5 + 0.5 \\sin(t)', value: (t) => 0.5 + 0.5 * Math.sin(TAU * t), text: 'Squeezed to half, and moved up. Now it goes from 0 to 1.' },
    { name: 'Bouncing', formula: '\\lvert \\sin(t) \\rvert', value: (t) => Math.abs(Math.sin(TAU * t)), text: 'The negative half is folded up, like a ball that hits the floor.' },
    { name: 'Filling up', formula: '\\operatorname{fract}(t)', value: (t) => t - Math.floor(t), text: 'Only the decimals of the time. It goes up, and starts again.' },
    { name: 'Blinking', formula: '\\operatorname{step}(0.5,\\ \\operatorname{fract}(t))', value: (t) => (t - Math.floor(t) >= 0.5 ? 1 : 0), text: 'All or nothing, like an indicator.' }
];

/** The same time through five different functions, on the headlights of the car. */
export function BlinkFigure() {
    const clock = useClock();
    const [chosen, setChosen] = useState(1);
    const { value, formula, text } = SHAPES[chosen];
    const curve = useMemo(() => curveOf(PLOT, (t) => value(t * SPEED), 640), [value]);
    const now = clock.time % PLOT.span;
    const level = value(now * SPEED);
    const light = clamp(level, 0, 1);

    return (
        <>
            <svg ref={clock.watch} viewBox="0 0 480 216" className="block w-full border-t">
                <rect x={0} y={0} width={222} height={216} fill="#15161b" />
                <FlatCar side="front" x={111} y={176} scale={92} headlights={Math.round(light * 32) / 32} />
                {[-0.52, 0.52].map((side) => (
                    <g key={side} opacity={light}>
                        <circle cx={111 + side * 92} cy={176 - 0.55 * 92} r={46} fill="#fff2c4" opacity={0.2} />
                        <circle cx={111 + side * 92} cy={176 - 0.55 * 92} r={24} fill="#fff2c4" opacity={0.4} />
                    </g>
                ))}
                <PlotFrame plot={PLOT} name={`${PLOT.span} seconds`} />
                <rect x={PLOT.left} y={plotY(PLOT, 1)} width={PLOT.right - PLOT.left} height={PLOT.unit} fill={C} opacity={0.08} />
                <polyline points={curve} fill="none" stroke={C} strokeWidth={3} strokeLinejoin="round" />
                <circle cx={plotX(PLOT, now)} cy={plotY(PLOT, level)} r={6.5} fill={C} stroke="var(--card)" strokeWidth={2} />
            </svg>
            <Controls>
                <div role="group" aria-label="Function" className="flex flex-wrap gap-2">
                    {SHAPES.map(({ name }, i) => (
                        <button
                            key={name}
                            type="button"
                            aria-pressed={i === chosen}
                            onClick={() => setChosen(i)}
                            className={cn('h-8 rounded-lg border px-2.5 text-sm font-medium outline-none focus-visible:ring-3 focus-visible:ring-ring/50', i === chosen ? 'border-foreground bg-foreground text-background' : 'hover:bg-secondary')}
                        >
                            {name}
                        </button>
                    ))}
                </div>
                <PlayButton clock={clock} />
            </Controls>
            <Readout
                items={[
                    { label: 'The function', value: <M>{formula}</M> },
                    { label: 'Its value', value: <span style={{ color: C }}>{show(level, 2)}</span>, note: `As light: ${show(light, 2)}` },
                    { label: 'What it does', value: <span className="font-sans text-sm font-normal">{text}</span> }
                ]}
            />
        </>
    );
}
