import { useState } from 'react';
import { PlayButton, useClock } from '../book/clock';
import { Control, Controls } from '../book/control';
import { Handle, LIGHT } from '../book/handle';
import { show, towards } from '../book/plane';
import { Wheel } from '../car/flat-car';
import { curveOf, PlotFrame, plotX, plotY, TAU, type Plot } from './curve';

const WHEEL = { x: 96, y: 118, radius: 72 };
const PLOT: Plot = { left: 212, right: 468, middle: WHEEL.y, unit: WHEEL.radius, span: 4, reach: 1 };

/** A wheel that turns, and the height of its valve through time. */
export function UnrollFigure() {
    const clock = useClock();
    const [speed, setSpeed] = useState(0.4);
    // The angle is kept, and not the time, so changing the speed does not make it jump
    const [offset, setOffset] = useState(0);
    const angle = offset + clock.time * speed * TAU;
    const valve = towards(angle);
    const at = { x: WHEEL.x + valve.x * WHEEL.radius, y: WHEEL.y - valve.y * WHEEL.radius };
    const change = (to: number) => {
        setOffset(offset + clock.time * (speed - to) * TAU);
        setSpeed(to);
    };
    const turn = (to: number) => {
        clock.setPlaying(false);
        setOffset(to - clock.time * speed * TAU);
    };

    return (
        <>
            <svg ref={clock.watch} viewBox="0 0 480 236" className="block w-full border-t">
                <PlotFrame plot={PLOT} name="the past" />
                <Wheel x={WHEEL.x} y={WHEEL.y} radius={WHEEL.radius} angle={angle} />
                {/* What was drawn some seconds ago is that far to the right */}
                <polyline points={curveOf(PLOT, (ago) => Math.sin(angle - ago * speed * TAU))} fill="none" stroke={LIGHT} strokeWidth={3} strokeLinejoin="round" />
                <line x1={at.x} y1={at.y} x2={PLOT.left} y2={at.y} stroke={LIGHT} strokeWidth={1.5} strokeDasharray="4 4" />
                <circle cx={plotX(PLOT, 0)} cy={plotY(PLOT, valve.y)} r={5} fill={LIGHT} />
                <Handle label="Valve of the wheel" text={`Height ${show(valve.y, 2)}`} value={(((angle / TAU) % 1) + 1) % 1 * 360} min={0} max={360} at={at} color={LIGHT} onDrag={({ x, y }) => turn(Math.atan2(WHEEL.y - y, x - WHEEL.x))} onStep={(direction) => turn(angle + direction * 0.1)} />
            </svg>
            <Controls>
                <PlayButton clock={clock} />
                <Control name="Speed" label="Turns per second" value={speed} text={show(speed, 2)} min={0.1} max={1.2} step={0.05} onChange={change} />
            </Controls>
        </>
    );
}
