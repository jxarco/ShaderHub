import { useCallback, useMemo, useState } from 'react';
import { PlayButton, useClock } from '../book/clock';
import { Control, Controls } from '../book/control';
import { LIGHT } from '../book/handle';
import { show } from '../book/plane';
import { M, Readout } from '../book/text';
import { FlatCar, Wheel } from '../car/flat-car';
import { curveOf, PlotFrame, plotX, plotY, TAU, type Plot } from './curve';

const PLOT: Plot = { left: 252, right: 466, middle: 108, unit: 62, span: 3, reach: 1.2 };
const CAR = { x: 112, ground: 176, scale: 44 };
/** How much a value of 1 moves the body. */
const TRAVEL = 14;

/** The body of a car over its springs, moved by a sine. */
export function WaveFigure() {
    const clock = useClock();
    const [amplitude, setAmplitude] = useState(0.7);
    const [frequency, setFrequency] = useState(0.8);
    const [phase, setPhase] = useState(0);
    const wave = useCallback((t: number) => amplitude * Math.sin(TAU * frequency * t + phase), [amplitude, frequency, phase]);
    const curve = useMemo(() => curveOf(PLOT, wave), [wave]);
    // The curve stays, and the point goes over it again and again
    const now = clock.time % PLOT.span;
    const height = wave(now);

    return (
        <>
            <svg ref={clock.watch} viewBox="0 0 480 206" className="block w-full border-t">
                <line x1={0} y1={CAR.ground} x2={228} y2={CAR.ground} stroke="var(--input)" strokeWidth={2} />
                {[-1.27, 1.29].map((x) => (
                    <Wheel key={x} x={CAR.x + x * CAR.scale} y={CAR.ground - 0.34 * CAR.scale} radius={0.34 * CAR.scale} angle={0} />
                ))}
                <FlatCar side="side" x={CAR.x} y={CAR.ground - 8 - height * TRAVEL} scale={CAR.scale} wheels={false} />
                {[-1.27, 1.29].map((x) => (
                    <Wheel key={x} x={CAR.x + x * CAR.scale} y={CAR.ground - 0.34 * CAR.scale} radius={0.34 * CAR.scale} angle={0} />
                ))}
                <PlotFrame plot={PLOT} name={`${PLOT.span} seconds`} />
                <polyline points={curve} fill="none" stroke={LIGHT} strokeWidth={3} strokeLinejoin="round" />
                <line x1={plotX(PLOT, now)} y1={plotY(PLOT, 0)} x2={plotX(PLOT, now)} y2={plotY(PLOT, height)} stroke={LIGHT} strokeWidth={1.5} strokeDasharray="3 3" />
                <circle cx={plotX(PLOT, now)} cy={plotY(PLOT, height)} r={6.5} fill={LIGHT} stroke="var(--card)" strokeWidth={2} />
            </svg>
            <Controls>
                <Control name={<>Amplitude, <M>A</M></>} label="Amplitude" value={amplitude} text={show(amplitude, 2)} min={0} max={1} step={0.05} onChange={setAmplitude} />
                <Control name={<>Frequency, <M>f</M></>} label="Frequency" value={frequency} text={show(frequency, 2)} min={0.2} max={3} step={0.1} onChange={setFrequency} />
                <Control name={<>Phase, <M>{'\\varphi'}</M></>} label="Phase" value={phase} text={show(phase, 2)} min={0} max={6.28} step={0.02} onChange={setPhase} />
                <PlayButton clock={clock} />
            </Controls>
            <Readout
                items={[
                    { label: 'Height now', value: <span style={{ color: LIGHT }}>{show(height, 2)}</span>, note: `Between ${show(-amplitude, 2)} and ${show(amplitude, 2)}` },
                    { label: 'Times per second', value: show(frequency, 2), note: 'Its frequency, in hertz' },
                    { label: <>Period, <M>{'1 / f'}</M></>, value: `${show(1 / frequency, 2)} s`, note: 'What it takes to repeat' }
                ]}
            />
        </>
    );
}
