import { useState } from 'react';
import { Choice } from '../book/choice';
import { Control, Controls } from '../book/control';
import { B, C } from '../book/handle';
import { OnOff } from '../book/on-off';
import { Grid, pair, place, PlaneArrow, times, towards, type Plane, type Vec2 } from '../book/plane';
import { M, Readout } from '../book/text';
import { FlatCar } from '../car/flat-car';
import { flatTurn, Placed, STILL, type Flat } from '../space/flat';

const PLANE: Plane = { width: 480, height: 310, unit: 34, origin: { x: 190, y: 222 } };
const RADIANS = Math.PI / 180;

type Order = 'turn' | 'move';

/** The same turn and the same movement, one before the other. */
export function OrderFigure() {
    const [order, setOrder] = useState<Order>('turn');
    const [angle, setAngle] = useState(50);
    const [distance, setDistance] = useState(5);
    const [other, setOther] = useState(false);
    const turned = angle * RADIANS;
    const straight: Vec2 = { x: distance, y: 0 };
    const around = times(towards(turned), distance);

    const ways: Record<Order, { middle: Flat; end: Flat }> = {
        turn: { middle: flatTurn(turned), end: flatTurn(turned, straight) },
        move: { middle: { ...STILL, move: straight }, end: flatTurn(turned, around) }
    };
    const { middle, end } = ways[order];
    // The way that the second step follows
    const arc = Array.from({ length: 25 }, (_, i) => place(PLANE, times(towards((turned * i) / 24), distance)));
    const car = <FlatCar side="above" x={0} y={0} scale={0.62} />;

    return (
        <>
            <svg viewBox={`0 0 ${PLANE.width} ${PLANE.height}`} className="block w-full border-t">
                <Grid plane={PLANE} />
                <Placed plane={PLANE} by={STILL} opacity={0.2}>
                    {car}
                </Placed>
                {other && (
                    <Placed plane={PLANE} by={ways[order === 'turn' ? 'move' : 'turn'].end} opacity={0.3}>
                        {car}
                    </Placed>
                )}
                <Placed plane={PLANE} by={middle} opacity={0.5}>
                    {car}
                </Placed>
                <Placed plane={PLANE} by={end}>{car}</Placed>
                {order === 'turn' ? (
                    <PlaneArrow plane={PLANE} to={straight} color={C} />
                ) : (
                    <>
                        <PlaneArrow plane={PLANE} to={straight} color={C} dashed />
                        <polyline points={arc.map(({ x, y }) => `${x},${y}`).join(' ')} fill="none" stroke={B} strokeWidth={3} strokeLinecap="round" />
                    </>
                )}
            </svg>
            <Controls>
                <Choice
                    label="Order"
                    options={[
                        { value: 'turn', name: 'Turn, and then move' },
                        { value: 'move', name: 'Move, and then turn' }
                    ]}
                    value={order}
                    onChange={setOrder}
                />
                <OnOff on={other} onChange={setOther}>
                    Show the other one too
                </OnOff>
                <Control name="Turn" label="Turn" value={angle} text={`${angle}°`} min={-90} max={180} step={5} onChange={setAngle} />
                <Control name="Move" label="Move" value={distance} text={`${distance} m`} min={0} max={6} step={0.5} onChange={setDistance} />
            </Controls>
            <Readout
                items={[
                    { label: 'As it is written', value: <M>{order === 'turn' ? "p' = T\\,R\\,p" : "p' = R\\,T\\,p"}</M>, note: 'It is read from right to left' },
                    { label: 'Where it ends', value: pair(end.move), note: order === 'turn' ? 'The movement does not know about the turn' : 'It turned around the zero, and not around itself' },
                    { label: 'Where it looks', value: `${angle}°`, note: 'The same in both' }
                ]}
            />
        </>
    );
}
