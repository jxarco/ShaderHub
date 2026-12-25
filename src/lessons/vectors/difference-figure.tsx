import { useState } from 'react';
import { A, B, C } from '../book/handle';
import { OnOff } from '../book/on-off';
import { Grid, Grip, lengthOf, minus, pair, place, PlaneArrow, show, type Plane, type Vec2 } from '../book/plane';
import { M, Readout } from '../book/text';
import { Cone, FlatCar } from '../car/flat-car';

const PLANE: Plane = { width: 480, height: 300, unit: 34, origin: { x: 104, y: 246 } };

/** Two positions, and the arrow from one to the other. */
export function DifferenceFigure() {
    const [car, setCar] = useState<Vec2>({ x: 2, y: 4.5 });
    const [cone, setCone] = useState<Vec2>({ x: 8, y: 2.5 });
    const [back, setBack] = useState(false);
    const [from, to] = back ? [cone, car] : [car, cone];
    const difference = minus(to, from);
    const [carAt, coneAt] = [place(PLANE, car), place(PLANE, cone)];

    return (
        <>
            <svg viewBox={`0 0 ${PLANE.width} ${PLANE.height}`} className="block w-full border-t">
                <Grid plane={PLANE} />
                <g opacity={0.55}>
                    <PlaneArrow plane={PLANE} to={car} color={A} width={2.5} name="a" />
                    <PlaneArrow plane={PLANE} to={cone} color={B} width={2.5} name="b" />
                </g>
                <FlatCar side="above" x={carAt.x} y={carAt.y} scale={15} />
                <Cone x={coneAt.x} y={coneAt.y} scale={26} />
                <PlaneArrow plane={PLANE} from={from} to={to} color={C} width={4} held name="c" />
                <Grip plane={PLANE} label="The car, a" at={car} color={A} onMove={setCar} />
                <Grip plane={PLANE} label="The cone, b" at={cone} color={B} onMove={setCone} />
            </svg>
            <div className="flex flex-wrap items-center gap-x-6 gap-y-3 border-t px-5 py-3.5">
                <M>{back ? `\\va - \\vb = (${show(car.x)} - ${show(cone.x)},\\ ${show(car.y)} - ${show(cone.y)})` : `\\vb - \\va = (${show(cone.x)} - ${show(car.x)},\\ ${show(cone.y)} - ${show(car.y)})`}</M>
                <div className="sm:ml-auto">
                    <OnOff on={back} onChange={setBack}>
                        From the cone to the car
                    </OnOff>
                </div>
            </div>
            <Readout
                items={[
                    { label: <><M>{'\\va'}</M>, where the car is</>, value: <span style={{ color: A }}>{pair(car)}</span> },
                    { label: <><M>{'\\vb'}</M>, where the cone is</>, value: <span style={{ color: B }}>{pair(cone)}</span> },
                    { label: <><M>{'\\vc'}</M>, from one to the other</>, value: <span style={{ color: C }}>{pair(difference)}</span>, note: `They are ${show(lengthOf(difference), 2)} m apart` }
                ]}
            />
        </>
    );
}
