import { useState } from 'react';
import { PlayButton, useClock } from '../book/clock';
import { Control, Controls } from '../book/control';
import { C, Label, LIGHT } from '../book/handle';
import { show } from '../book/plane';
import { TAU } from './curve';

const COUNT = 29;
const [LEFT, GAP, MIDDLE, TALL] = [22, 15.6, 92, 46];
const WATCHED = 14;

/** People that only stand up and sit down, and a wave that travels. */
export function TravelFigure() {
    const clock = useClock();
    const [delay, setDelay] = useState(0.35);
    const height = (i: number) => Math.sin(TAU * 0.45 * clock.time - i * delay);

    return (
        <>
            <svg ref={clock.watch} viewBox="0 0 480 190" className="block w-full border-t">
                <line x1={LEFT + WATCHED * GAP} y1={MIDDLE - TALL} x2={LEFT + WATCHED * GAP} y2={MIDDLE + TALL} stroke={C} strokeWidth={2} strokeDasharray="4 4" />
                {Array.from({ length: COUNT }, (_, i) => {
                    const [x, y] = [LEFT + i * GAP, MIDDLE - height(i) * TALL];
                    const color = i === WATCHED ? C : LIGHT;
                    return (
                        <g key={i} fill={color} opacity={i === WATCHED ? 1 : 0.75}>
                            <circle cx={x} cy={y} r={5} />
                            <path d={`M${x - 5.5} ${y + 20} V${y + 12} Q${x - 5.5} ${y + 7} ${x} ${y + 7} Q${x + 5.5} ${y + 7} ${x + 5.5} ${y + 12} V${y + 20} Z`} />
                        </g>
                    );
                })}
                <Label at={{ x: LEFT + WATCHED * GAP, y: 178 }} color={C}>
                    only up and down
                </Label>
            </svg>
            <Controls>
                <PlayButton clock={clock} />
                <Control name="Phase from one to the next" label="Phase from one person to the next" value={delay} text={show(delay, 2)} min={-0.8} max={0.8} step={0.05} onChange={setDelay} />
            </Controls>
        </>
    );
}
