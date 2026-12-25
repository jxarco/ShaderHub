import { useState } from 'react';
import { A, B, C } from '../book/handle';
import { OnOff } from '../book/on-off';
import { add, Grid, Grip, lengthOf, pair, place, PlaneArrow, show, type Plane, type Vec2 } from '../book/plane';
import { M, Readout } from '../book/text';
import { FlatCar } from '../car/flat-car';

const PLANE: Plane = { width: 480, height: 300, unit: 36, origin: { x: 132, y: 206 } };
const LIMITS = { min: { x: -3, y: -2 }, max: { x: 5, y: 4 } };

/** One arrow after the other, in any order. */
export function SumFigure() {
    const [a, setA] = useState<Vec2>({ x: 4, y: 0.5 });
    const [b, setB] = useState<Vec2>({ x: 1, y: 2.5 });
    const [other, setOther] = useState(false);
    const sum = add(a, b);
    const end = place(PLANE, sum);

    return (
        <>
            <svg viewBox={`0 0 ${PLANE.width} ${PLANE.height}`} className="block w-full border-t">
                <Grid plane={PLANE} />
                {lengthOf(sum) > 0.4 && (
                    <g opacity={0.3}>
                        <FlatCar side="above" x={end.x} y={end.y} scale={13} angle={Math.atan2(b.y, b.x)} />
                    </g>
                )}
                {other && (
                    <g opacity={0.45}>
                        <PlaneArrow plane={PLANE} to={b} color={B} />
                        <PlaneArrow plane={PLANE} from={b} to={sum} color={A} />
                    </g>
                )}
                <PlaneArrow plane={PLANE} to={sum} color={C} width={4} name="c" />
                <PlaneArrow plane={PLANE} to={a} color={A} width={3.5} held name="a" />
                <PlaneArrow plane={PLANE} from={a} to={sum} color={B} width={3.5} held name="b" />
                <Grip plane={PLANE} label="The ferry, a" at={a} color={A} {...LIMITS} onMove={setA} />
                <Grip plane={PLANE} label="The car, b" at={sum} color={B} min={add(a, { x: -4, y: -3 })} max={{ x: Math.min(9, a.x + 4), y: Math.min(5, a.y + 4) }} onMove={(to) => setB({ x: to.x - a.x, y: to.y - a.y })} />
            </svg>
            <div className="flex flex-wrap gap-2 border-t px-5 py-3.5">
                <OnOff on={other} onChange={setOther}>
                    Show them in the other order
                </OnOff>
            </div>
            <Readout
                items={[
                    { label: <><M>{'\\va'}</M>, the ferry over the sea</>, value: <span style={{ color: A }}>{pair(a)}</span> },
                    { label: <><M>{'\\vb'}</M>, the car over the ferry</>, value: <span style={{ color: B }}>{pair(b)}</span> },
                    { label: <><M>{'\\vc = \\va + \\vb'}</M>, the car over the sea</>, value: <span style={{ color: C }}>{pair(sum)}</span>, note: `${show(a.x)} + ${show(b.x)}, and ${show(a.y)} + ${show(b.y)}` }
                ]}
            />
        </>
    );
}
