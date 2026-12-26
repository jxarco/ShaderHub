import { useState } from 'react';
import { Choice } from '../book/choice';
import { Controls } from '../book/control';
import { B, C, Handle } from '../book/handle';
import { add, dot2, Grid, Grip, minus, pair, place, PlaneArrow, read, show, times, towards, type Plane, type Vec2 } from '../book/plane';
import { Readout } from '../book/text';
import { Cone, FlatCar } from '../car/flat-car';
import { flatApply, flatTurn, type Flat } from '../space/flat';

const PLANE: Plane = { width: 480, height: 310, unit: 34, origin: { x: 70, y: 262 } };
const RADIANS = Math.PI / 180;
const NOSE = 2.4;
const LINES = Array.from({ length: 41 }, (_, i) => i - 20);

/** One cone, and the numbers that it has for the world and for the car. */
export function SpacesFigure() {
    const [space, setSpace] = useState<'world' | 'car'>('world');
    const [car, setCar] = useState<Vec2>({ x: 4, y: 2.5 });
    const [angle, setAngle] = useState(25);
    const [cone, setCone] = useState<Vec2>({ x: 9, y: 6 });
    const by: Flat = flatTurn(angle * RADIANS, car);
    // Undoing it: first the movement, and then the turn
    const way = minus(cone, car);
    const local: Vec2 = { x: dot2(way, by.right), y: dot2(way, by.up) };
    const corner = space === 'world' ? { x: cone.x, y: 0 } : flatApply(by, { x: local.x, y: 0 });
    const start = space === 'world' ? { x: 0, y: 0 } : car;
    const [at, coneAt] = [place(PLANE, car), place(PLANE, cone)];
    const line = (from: Vec2, to: Vec2) => {
        const [a, b] = [place(PLANE, flatApply(by, from)), place(PLANE, flatApply(by, to))];
        return `M${a.x.toFixed(1)} ${a.y.toFixed(1)}L${b.x.toFixed(1)} ${b.y.toFixed(1)}`;
    };

    return (
        <>
            <svg viewBox={`0 0 ${PLANE.width} ${PLANE.height}`} className="block w-full border-t">
                {space === 'world' ? (
                    <Grid plane={PLANE} />
                ) : (
                    <>
                        <path d={LINES.map((i) => line({ x: i, y: -20 }, { x: i, y: 20 }) + line({ x: -20, y: i }, { x: 20, y: i })).join('')} stroke="var(--border)" opacity={0.8} />
                        <path d={line({ x: -20, y: 0 }, { x: 20, y: 0 }) + line({ x: 0, y: -20 }, { x: 0, y: 20 })} stroke="var(--muted-foreground)" strokeWidth={1.25} opacity={0.7} />
                    </>
                )}
                <FlatCar side="above" x={at.x} y={at.y} scale={26} angle={angle * RADIANS} />
                <PlaneArrow plane={PLANE} from={start} to={corner} color={B} width={3.5} />
                <PlaneArrow plane={PLANE} from={corner} to={cone} color={C} width={3.5} />
                <Cone x={coneAt.x} y={coneAt.y} scale={44} />
                <Handle
                    label="Where the car looks"
                    text={`${angle} degrees`}
                    value={angle}
                    min={-180}
                    max={180}
                    at={place(PLANE, add(car, times(towards(angle * RADIANS), NOSE)))}
                    color="var(--foreground)"
                    onDrag={(to) => {
                        const { x, y } = minus(read(PLANE, to), car);
                        setAngle(Math.round(Math.atan2(y, x) / RADIANS));
                    }}
                    onStep={(direction) => setAngle(angle + direction * 5)}
                />
                <Grip plane={PLANE} label="The car" at={car} color="var(--foreground)" min={{ x: 0, y: 0 }} max={{ x: 11, y: 7 }} onMove={setCar} />
                <Grip plane={PLANE} label="The cone" at={cone} color="#e8573a" min={{ x: -1, y: -1 }} max={{ x: 11.5, y: 7 }} onMove={setCone} />
            </svg>
            <Controls>
                <Choice
                    label="Who measures"
                    options={[
                        { value: 'world', name: 'The world measures' },
                        { value: 'car', name: 'The car measures' }
                    ]}
                    value={space}
                    onChange={setSpace}
                />
            </Controls>
            <Readout
                items={[
                    { label: 'The cone, for the world', value: pair(cone), note: 'From the corner of the floor' },
                    { label: 'The cone, for the car', value: pair(local), note: `${show(Math.abs(local.x))} ${local.x < 0 ? 'behind' : 'ahead'}, and ${show(Math.abs(local.y))} to the ${local.y < 0 ? 'right' : 'left'}` },
                    { label: 'What you have moved', value: <span className="font-sans text-sm font-normal">Turn only the car: the first numbers stay, and the second ones change</span> }
                ]}
            />
        </>
    );
}
