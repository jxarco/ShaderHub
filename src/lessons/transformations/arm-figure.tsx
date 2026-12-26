import { useState } from 'react';
import { Controls } from '../book/control';
import { A, B, C, Handle } from '../book/handle';
import { OnOff } from '../book/on-off';
import { add, clamp, minus, place, read, times, towards, type Plane, type Vec2 } from '../book/plane';
import { Readout } from '../book/text';
import { FlatCar } from '../car/flat-car';

const PLANE: Plane = { width: 480, height: 290, unit: 46, origin: { x: 84, y: 214 } };
const RADIANS = Math.PI / 180;
/** From the shoulder to the hand. */
const PARTS = [
    { name: 'Arm', length: 2.7, width: 26, color: A },
    { name: 'Forearm', length: 2.3, width: 20, color: B },
    { name: 'Hand', length: 0.9, width: 14, color: C }
];
const START = [68, -78, -40];
const turn = (angle: number) => ((((angle + 180) % 360) + 360) % 360) - 180;

/** A robot of a factory. Each part is placed from the one that holds it, or from the floor. */
export function ArmFigure() {
    const [angles, setAngles] = useState(START);
    const [together, setTogether] = useState(true);

    // Without the hierarchy, each part stays where it was, and only knows its own angle
    const place3 = (values: number[]) => {
        let [at, heading]: [Vec2, number] = [{ x: 0, y: 0 }, 0];
        return PARTS.map(({ length }, i) => {
            heading += values[i];
            const from = at;
            at = add(from, times(towards(heading * RADIANS), length));
            return { from, to: at, heading };
        });
    };
    const rest = place3(START);
    const joined = place3(angles);
    const parts = together
        ? joined
        : PARTS.map(({ length }, i) => {
              const heading = rest[i].heading + angles[i] - START[i];
              return { from: rest[i].from, to: add(rest[i].from, times(towards(heading * RADIANS), length)), heading };
          });
    const set = (part: number, angle: number) => setAngles(angles.map((old, i) => (i === part ? turn(Math.round(angle)) : old)));
    const base = place(PLANE, { x: 0, y: 0 });

    return (
        <>
            <svg viewBox={`0 0 ${PLANE.width} ${PLANE.height}`} className="block w-full border-t">
                <line x1={0} y1={262} x2={480} y2={262} stroke="var(--input)" strokeWidth={2} />
                <FlatCar side="side" x={352} y={262} scale={52} />
                <path d={`M${base.x - 40} 262 L${base.x - 24} ${base.y} A24 24 0 0 1 ${base.x + 24} ${base.y} L${base.x + 40} 262 Z`} fill="var(--input)" />
                {parts.map(({ from, to }, i) => {
                    const [a, b] = [place(PLANE, from), place(PLANE, to)];
                    const { width, color } = PARTS[i];
                    return (
                        <g key={i}>
                            <line x1={a.x} y1={a.y} x2={b.x} y2={b.y} stroke={`color-mix(in srgb, ${color} 55%, var(--card))`} strokeWidth={width} strokeLinecap="round" />
                            <circle cx={a.x} cy={a.y} r={width / 2 - 5} fill="var(--card)" stroke={color} strokeWidth={2.5} />
                        </g>
                    );
                })}
                {parts.map(({ from, to, heading }, i) => (
                    <Handle
                        key={i}
                        label={`Turn the ${PARTS[i].name.toLowerCase()}`}
                        text={`${angles[i]} degrees`}
                        value={angles[i]}
                        min={-180}
                        max={180}
                        at={place(PLANE, to)}
                        color={PARTS[i].color}
                        onDrag={(point) => {
                            const { x, y } = minus(read(PLANE, point), from);
                            // Its own angle is what is left after the ones before it
                            set(i, angles[i] + Math.atan2(y, x) / RADIANS - heading);
                        }}
                        onStep={(direction) => set(i, clamp(angles[i] + direction * 4, -180, 180))}
                    />
                ))}
            </svg>
            <Controls>
                <OnOff on={together} onChange={setTogether}>
                    Each part hangs from the one before
                </OnOff>
            </Controls>
            <Readout
                items={PARTS.map(({ name, color }, i) => ({
                    label: name,
                    value: <span style={{ color }}>{angles[i]}°</span>,
                    note: i ? `From the ${PARTS[i - 1].name.toLowerCase()}. From the floor, ${turn(Math.round(joined[i].heading))}°` : 'From the floor'
                }))}
            />
        </>
    );
}
