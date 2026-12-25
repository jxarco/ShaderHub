import { useState } from 'react';
import { Arrow, B, C, Handle } from '../book/handle';
import { Grid, Grip, cross2, dot2, lengthOf, minus, pair, place, PlaneArrow, read, show, times, towards, type Plane, type Vec2 } from '../book/plane';
import { M, Readout } from '../book/text';
import { Cone, FlatCar } from '../car/flat-car';

const PLANE: Plane = { width: 480, height: 300, unit: 36, origin: { x: 210, y: 150 } };
const CAR: Vec2 = { x: 0, y: 0 };
/** Where the sensors start to beep. */
const ZONES = [
    { reach: 4.1, color: 'var(--success)', text: 'Something is near' },
    { reach: 3.4, color: 'var(--light)', text: 'Careful' },
    { reach: 2.7, color: 'var(--destructive)', text: 'Stop!' }
];
const NOSE = 3;

/** A parking sensor: what a car can know about a cone with nothing but vectors. In the end, with the formulas. */
export function SensorFigure({ formulas }: { formulas?: true }) {
    const [cone, setCone] = useState<Vec2>({ x: 3, y: 2 });
    const [angle, setAngle] = useState(0);
    const forward = towards(angle);
    const difference = minus(cone, CAR);
    const distance = lengthOf(difference);
    const ahead = dot2(forward, difference);
    const left = cross2(forward, difference);
    const zone = ZONES.findLast(({ reach }) => distance <= reach);
    const nose = times(forward, NOSE);
    const [from, to] = [place(PLANE, CAR), place(PLANE, cone)];

    return (
        <>
            <svg viewBox={`0 0 ${PLANE.width} ${PLANE.height}`} className="block w-full border-t">
                <Grid plane={PLANE} axes={false} />
                {ZONES.map(({ reach, color }) => (
                    <circle key={reach} cx={from.x} cy={from.y} r={reach * PLANE.unit} fill={color} fillOpacity={zone?.reach === reach ? 0.22 : 0} stroke={color} strokeWidth={1.5} strokeOpacity={0.5} />
                ))}
                <FlatCar side="above" x={from.x} y={from.y} scale={PLANE.unit} angle={angle} />
                <PlaneArrow plane={PLANE} to={cone} color={C} held />
                <Arrow from={from} to={place(PLANE, times(forward, NOSE - 0.32))} color={B} />
                <Handle
                    label="Where the car looks"
                    text={`${Math.round((angle * 180) / Math.PI)} degrees`}
                    value={(angle * 180) / Math.PI}
                    min={-180}
                    max={180}
                    at={place(PLANE, nose)}
                    color={B}
                    onDrag={(point) => {
                        const { x, y } = read(PLANE, point);
                        setAngle((Math.round((Math.atan2(y, x) * 180) / Math.PI / 5) * 5 * Math.PI) / 180);
                    }}
                    onStep={(direction) => setAngle(angle + (direction * 5 * Math.PI) / 180)}
                />
                <Cone x={to.x} y={to.y} scale={PLANE.unit * 0.8} />
                <Grip plane={PLANE} label="The cone" at={cone} color="#c4232b" snap={0.1} onMove={(to) => lengthOf(to) > 0.4 && setCone(to)} />
            </svg>
            <Readout
                items={[
                    {
                        label: formulas ? <M>{'\\lvert \\vc \\rvert'}</M> : 'How far is it?',
                        value: `${show(distance)} m`,
                        note: formulas ? <>The length of <M>{'\\vc'}</M> = {pair(difference)}</> : (zone?.text ?? 'Nothing near')
                    },
                    { label: formulas ? <M>{'\\vb \\cdot \\vc'}</M> : 'In front or behind?', value: formulas ? show(ahead) : ahead > 0.05 ? 'In front' : ahead < -0.05 ? 'Behind' : 'Beside', note: `${show(Math.abs(ahead))} m ${ahead < -0.05 ? 'behind' : 'ahead'}` },
                    { label: formulas ? <M>{'\\vb \\times \\vc'}</M> : 'To which side?', value: formulas ? show(left) : left > 0.05 ? 'Left' : left < -0.05 ? 'Right' : 'Straight', note: `${show(Math.abs(left))} m to its ${left < -0.05 ? 'right' : 'left'}` }
                ]}
            />
        </>
    );
}
