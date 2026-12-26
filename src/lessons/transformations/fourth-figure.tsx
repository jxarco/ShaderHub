import { useState } from 'react';
import { Choice } from '../book/choice';
import { Control, Controls } from '../book/control';
import { A, B, C, Label } from '../book/handle';
import { add, Grid, Grip, pair, place, PlaneArrow, type Plane, type Vec2 } from '../book/plane';
import { Readout } from '../book/text';
import { FlatCar } from '../car/flat-car';
import { MatrixView } from '../space/matrix-view';
import { flatApply, flatTurn, Placed } from '../space/flat';

const PLANE: Plane = { width: 480, height: 290, unit: 38, origin: { x: 96, y: 224 } };
const VALUES: Record<'point' | 'direction', Vec2> = { point: { x: 1.3, y: 0.45 }, direction: { x: 1, y: 0 } };

/** The same table, for something that has a place and for something that does not. */
export function FourthFigure() {
    const [what, setWhat] = useState<'point' | 'direction'>('point');
    const [move, setMove] = useState<Vec2>({ x: 5, y: 2 });
    const [angle, setAngle] = useState(30);
    const by = flatTurn((angle * Math.PI) / 180, move);
    const value = VALUES[what];
    const w = what === 'point' ? 1 : 0;
    const result = flatApply({ ...by, move: w ? move : { x: 0, y: 0 } }, value);
    const at = place(PLANE, result);

    return (
        <>
            <svg viewBox={`0 0 ${PLANE.width} ${PLANE.height}`} className="block w-full border-t">
                <Grid plane={PLANE} />
                <Placed plane={PLANE} by={by}>
                    <FlatCar side="above" x={0} y={0} scale={0.65} />
                </Placed>
                {what === 'point' ? (
                    <>
                        <PlaneArrow plane={PLANE} to={move} color={C} />
                        <circle cx={at.x} cy={at.y} r={6.5} fill={A} stroke="var(--card)" strokeWidth={2} />
                        <Label at={{ x: at.x, y: at.y - 18 }} color={A}>
                            headlight
                        </Label>
                    </>
                ) : (
                    <PlaneArrow plane={PLANE} from={move} to={add(move, { x: result.x * 2.6, y: result.y * 2.6 })} color={A} width={4} />
                )}
                <Grip plane={PLANE} label="Move the car" at={move} color={C} min={{ x: 0, y: 0 }} max={{ x: 7, y: 4 }} onMove={setMove} />
            </svg>
            <Controls>
                <Choice
                    label="What goes through the table"
                    options={[
                        { value: 'point', name: 'A point: its headlight' },
                        { value: 'direction', name: 'A direction: where it looks' }
                    ]}
                    value={what}
                    onChange={setWhat}
                />
                <Control name="Turn" label="Turn" value={angle} text={`${angle}°`} min={-180} max={180} step={5} onChange={setAngle} />
            </Controls>
            <div className="flex flex-wrap items-center justify-center gap-x-3 gap-y-3 border-t px-5 py-4">
                <MatrixView rows={[[by.right.x, by.up.x, move.x], [by.right.y, by.up.y, move.y], [0, 0, 1]]} label="The matrix" colors={[undefined, undefined, C]} />
                <span aria-hidden>×</span>
                <MatrixView rows={[[value.x], [value.y], [w]]} label="What goes in" colors={[A]} />
                <span aria-hidden>=</span>
                <MatrixView rows={[[result.x], [result.y], [w]]} label="What comes out" colors={[A]} />
            </div>
            <Readout
                items={[
                    { label: 'The number at the end', value: <span style={{ color: B }}>{w}</span>, note: w ? 'The last column counts once' : 'The last column counts zero times' },
                    { label: 'What comes out', value: pair(result, 2), note: w ? 'It moves with the car' : 'Move the car: it does not change' }
                ]}
            />
        </>
    );
}
