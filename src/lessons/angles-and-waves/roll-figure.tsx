import { useState } from 'react';
import { Button } from '@/components/ui/button';
import { C, Handle, Label, LIGHT } from '../book/handle';
import { clamp, show } from '../book/plane';
import { M, Readout } from '../book/text';
import { Wheel } from '../car/flat-car';
import { TAU } from './curve';

const RADIUS = 52;
const START = 64;
const GROUND = 140;
const LIMIT = 7;
const PLACES = [
    { label: '1 radian', angle: 1 },
    { label: 'A quarter', angle: TAU / 4 },
    { label: 'Half', angle: TAU / 2 },
    { label: 'A whole turn', angle: TAU }
];

/** A wheel that leaves on the ground the piece of tire that has touched it. */
export function RollFigure() {
    const [angle, setAngle] = useState(1);
    const x = START + angle * RADIUS;
    const move = (to: number) => setAngle(clamp(to, 0, LIMIT));
    // The mark starts at the bottom, and goes up by the back while the wheel advances
    const mark = { x: x - Math.sin(angle) * RADIUS, y: GROUND - RADIUS + Math.cos(angle) * RADIUS };
    const arc = Math.min(angle, TAU - 0.001);
    const from = { x: x - Math.sin(arc) * RADIUS, y: GROUND - RADIUS + Math.cos(arc) * RADIUS };

    return (
        <>
            <svg viewBox="0 0 480 190" className="block w-full border-t">
                <line x1={0} y1={GROUND + 3} x2={480} y2={GROUND + 3} stroke="var(--input)" strokeWidth={2} />
                {[0, 1, 2, 3, 4, 5, 6, 7].map((radius) => (
                    <g key={radius}>
                        <line x1={START + radius * RADIUS} y1={GROUND + 4} x2={START + radius * RADIUS} y2={GROUND + 13} stroke="var(--muted-foreground)" />
                        <Label at={{ x: START + radius * RADIUS, y: GROUND + 24 }}>{String(radius)}</Label>
                    </g>
                ))}
                <line x1={START + (TAU / 2) * RADIUS} y1={GROUND - 4} x2={START + (TAU / 2) * RADIUS} y2={GROUND + 13} stroke={LIGHT} strokeWidth={2} />
                <Label at={{ x: START + (TAU / 2) * RADIUS + 7, y: GROUND + 40 }} color={LIGHT}>
                    π
                </Label>
                <line x1={START + TAU * RADIUS} y1={GROUND - 4} x2={START + TAU * RADIUS} y2={GROUND + 13} stroke={LIGHT} strokeWidth={2} />
                <Label at={{ x: START + TAU * RADIUS + 7, y: GROUND + 40 }} color={LIGHT}>
                    2π
                </Label>
                <Wheel x={x} y={GROUND - RADIUS} radius={RADIUS} angle={-angle - Math.PI / 2} />
                {angle > 0.01 && (
                    <>
                        <path d={`M${x} ${GROUND} A${RADIUS} ${RADIUS} 0 ${arc > Math.PI ? 1 : 0} 1 ${from.x} ${from.y}`} fill="none" stroke={C} strokeWidth={6} />
                        <line x1={START} y1={GROUND + 3} x2={x} y2={GROUND + 3} stroke={C} strokeWidth={6} />
                        <path d={`M${x} ${GROUND - RADIUS} L${x} ${GROUND} M${x} ${GROUND - RADIUS} L${mark.x} ${mark.y}`} stroke="#ffffff" strokeWidth={2} strokeDasharray="4 3" />
                    </>
                )}
                <circle cx={mark.x} cy={mark.y} r={5} fill={C} stroke="var(--card)" strokeWidth={2} />
                <Handle label="The wheel" text={`${show(angle, 2)} radians`} value={angle} min={0} max={LIMIT} at={{ x, y: GROUND - RADIUS }} color="var(--foreground)" onDrag={(to) => move((to.x - START) / RADIUS)} onStep={(direction) => move(angle + direction * 0.1)} />
            </svg>
            <div className="flex flex-wrap gap-2 border-t px-5 py-3.5">
                {PLACES.map(({ label, angle }) => (
                    <Button key={label} variant="outline" onClick={() => setAngle(angle)}>
                        {label}
                    </Button>
                ))}
            </div>
            <Readout
                items={[
                    { label: 'In radians', value: <span style={{ color: C }}>{show(angle, 2)}</span>, note: <>Also the distance, in radii</> },
                    { label: 'In degrees', value: `${show((angle / TAU) * 360, 0)}°`, note: <M>{'\\theta \\times 180 / \\pi'}</M> },
                    { label: 'In turns', value: show(angle / TAU, 2), note: <M>{'\\theta / 2\\pi'}</M> }
                ]}
            />
        </>
    );
}
