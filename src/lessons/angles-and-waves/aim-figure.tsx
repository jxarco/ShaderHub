import { useState } from 'react';
import { C } from '../book/handle';
import { OnOff } from '../book/on-off';
import { Grid, Grip, lengthOf, pair, place, PlaneArrow, show, times, towards, type Plane, type Vec2 } from '../book/plane';
import { M, Readout } from '../book/text';
import { Cone, FlatCar } from '../car/flat-car';

const PLANE: Plane = { width: 480, height: 300, unit: 36, origin: { x: 240, y: 150 } };
const DEGREES = 180 / Math.PI;

/** A car that turns to look at the cone, with the good function or with the one that looks good. */
export function AimFigure() {
    const [cone, setCone] = useState<Vec2>({ x: 3.5, y: 2 });
    const [both, setBoth] = useState(true);
    const angle = both ? Math.atan2(cone.y, cone.x) : Math.atan(cone.y / (cone.x || 1e-9));
    const wrong = Math.cos(angle - Math.atan2(cone.y, cone.x)) < 0.99;
    const [center, at] = [{ x: 0, y: 0 }, cone].map((point) => place(PLANE, point));
    const look = place(PLANE, times(towards(angle), 14));

    return (
        <>
            <svg viewBox={`0 0 ${PLANE.width} ${PLANE.height}`} className="block w-full border-t">
                <rect x={0} y={0} width={PLANE.origin.x} height={PLANE.height} fill="var(--secondary)" opacity={0.6} />
                <Grid plane={PLANE} />
                <line x1={center.x} y1={center.y} x2={look.x} y2={look.y} stroke={wrong ? 'var(--destructive)' : 'var(--light)'} strokeWidth={16} opacity={0.25} />
                <PlaneArrow plane={PLANE} to={cone} color={C} held />
                <FlatCar side="above" x={center.x} y={center.y} scale={26} angle={angle} />
                <Cone x={at.x} y={at.y} scale={28} />
                <Grip plane={PLANE} label="The cone" at={cone} color={C} snap={0.1} onMove={(to) => lengthOf(to) > 0.5 && setCone(to)} />
            </svg>
            <div className="flex flex-wrap items-center gap-x-6 gap-y-3 border-t px-5 py-3.5">
                <M>{both ? `\\operatorname{atan2}(${show(cone.y)},\\ ${show(cone.x)}) = ${show(angle, 2)}` : `\\operatorname{atan}(${show(cone.y)} / ${show(cone.x)}) = ${show(angle, 2)}`}</M>
                <div className="sm:ml-auto">
                    <OnOff on={both} onChange={setBoth}>
                        Use atan2
                    </OnOff>
                </div>
            </div>
            <Readout
                items={[
                    { label: <>Towards the cone, <M>{'\\vc'}</M></>, value: <span style={{ color: C }}>{pair(cone)}</span> },
                    { label: 'Angle of the car', value: `${show(angle * DEGREES, 0)}°`, note: `${show(angle, 2)} radians` },
                    { label: 'Does it look at the cone?', value: <span className={wrong ? 'text-destructive' : undefined}>{wrong ? 'No' : 'Yes'}</span>, note: wrong ? 'It looks the opposite way' : both ? 'All around' : 'Only on the right half' }
                ]}
            />
        </>
    );
}
