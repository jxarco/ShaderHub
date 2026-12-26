import { useState } from 'react';
import { Controls } from '../book/control';
import { A, B, Handle, Label } from '../book/handle';
import { add, dot2, Grid, Grip, minus, place, read, show, times, towards, type Plane, type Vec2 } from '../book/plane';
import { Readout } from '../book/text';
import { Cone, FlatCar } from '../car/flat-car';
import { Placed, type Flat } from '../space/flat';
import { apply, lookAt, viewMatrix } from '../space/matrix';
import { MatrixView } from '../space/matrix-view';
import { CONES, FlatCamera, FlatSet, inWorld } from './film-set';

const WORLD: Plane = { width: 360, height: 270, unit: 23, origin: { x: 180, y: 130 } };
/** In this one, the camera is always in the same place. */
const VIEW: Plane = { ...WORLD, origin: { x: 180, y: 222 } };
const RADIANS = Math.PI / 180;
const HALF = 30 * RADIANS;
const HEIGHT = 1.2;
const FOLLOWED = CONES[0];
const LINES = Array.from({ length: 21 }, (_, i) => i - 10);
const FLOOR = LINES.map((i) => `M${i} -10V10M-10 ${i}H10`).join('');

/** On one side the camera moves, and on the other one everything else does. */
export function ViewFigure() {
    const [at, setAt] = useState<Vec2>({ x: 2.5, y: -4 });
    const [angle, setAngle] = useState(110);
    const forward = towards(angle * RADIANS);
    const right: Vec2 = { x: forward.y, y: -forward.x };
    const matrix = viewMatrix(lookAt(inWorld(at, HEIGHT), inWorld(add(at, forward), HEIGHT)));
    // Where the camera sees the axes and the zero of the world
    const seen: Flat = { right: { x: right.x, y: forward.x }, up: { x: right.y, y: forward.y }, move: { x: -dot2(at, right), y: -dot2(at, forward) } };
    const cone = inWorld(FOLLOWED);
    const numbers = (values: number[]) => `(${values.map((value) => show(value)).join(', ')})`;
    const ring = (plane: Plane, to: Vec2) => {
        const { x, y } = place(plane, to);
        return <circle cx={x} cy={y} r={20} fill="none" stroke={B} strokeWidth={2.5} />;
    };
    const way = minus(FOLLOWED, at);

    return (
        <>
            <div className="grid border-t sm:grid-cols-2">
                <svg viewBox={`0 0 ${WORLD.width} ${WORLD.height}`} className="block w-full">
                    <Grid plane={WORLD} axes={false} numbers={false} />
                    <FlatCamera plane={WORLD} at={at} angle={angle * RADIANS} half={HALF} />
                    <FlatSet plane={WORLD} />
                    {ring(WORLD, FOLLOWED)}
                    <Handle
                        label="Where the camera looks"
                        text={`${angle} degrees`}
                        value={angle}
                        min={-180}
                        max={180}
                        at={place(WORLD, add(at, times(forward, 2.2)))}
                        color="var(--foreground)"
                        onDrag={(to) => {
                            const { x, y } = minus(read(WORLD, to), at);
                            setAngle(Math.round(Math.atan2(y, x) / RADIANS));
                        }}
                        onStep={(direction) => setAngle(angle + direction * 5)}
                    />
                    <Grip plane={WORLD} label="The camera" at={at} color={A} snap={0.1} min={{ x: -7, y: -5 }} max={{ x: 7, y: 5 }} onMove={setAt} />
                    <Label at={{ x: 14, y: 254 }} anchor="start">
                        The camera moves
                    </Label>
                </svg>
                <svg viewBox={`0 0 ${VIEW.width} ${VIEW.height}`} className="block w-full max-sm:border-t sm:border-l">
                    <Placed plane={VIEW} by={seen}>
                        <path d={FLOOR} stroke="var(--border)" strokeWidth={1 / VIEW.unit} />
                        <FlatCar side="above" x={0} y={0} scale={1} />
                        {CONES.map(({ x, y }, i) => (
                            <Cone key={i} x={x} y={-y} scale={1.4} />
                        ))}
                    </Placed>
                    <FlatCamera plane={VIEW} at={{ x: 0, y: 0 }} angle={Math.PI / 2} half={HALF} />
                    {ring(VIEW, { x: dot2(way, right), y: dot2(way, forward) })}
                    <Label at={{ x: 14, y: 254 }} anchor="start">
                        The world moves
                    </Label>
                </svg>
            </div>
            <Controls>
                <span className="flex-[1_1_200px] text-sm text-muted-foreground">The view matrix, which takes one drawing to the other</span>
                <MatrixView rows={matrix} label="The view matrix" />
            </Controls>
            <Readout
                items={[
                    { label: 'The cone, in the world', value: numbers(cone), note: 'It never changes' },
                    { label: 'The cone, for the camera', value: <span style={{ color: B }}>{numbers(apply(matrix, cone))}</span>, note: 'To its right, up, and behind' },
                    { label: 'The camera, for itself', value: '(0.0, 0.0, 0.0)', note: 'It is always the center' }
                ]}
            />
        </>
    );
}
