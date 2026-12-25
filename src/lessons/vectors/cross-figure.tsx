import { useState } from 'react';
import { Control, Controls } from '../book/control';
import { A, Arrow, B, C, Label, type Point } from '../book/handle';
import { show } from '../book/plane';
import { M, Readout } from '../book/text';
import { MIDDLE, toScreen, toView, type Vec3 } from '../car/raster';
import { useTurn } from '../car/screen';

const [WIDTH, HEIGHT] = [480, 300];
const CAMERA = { distance: 9, focal: 3.6 };
const LONG = 1.5;
const SIZE = 2;

/** Two vectors on the floor, and the one that is perpendicular to both. */
export function CrossFigure() {
    const [angle, setAngle] = useState(70);
    const [long, setLong] = useState(1.3);
    const { turn, props } = useTurn();
    const at = ([x, y, z]: Vec3): Point => toScreen(toView([x, y + MIDDLE - 0.35, z], { ...CAMERA, ...turn }), CAMERA.focal, WIDTH, HEIGHT);
    const radians = (angle * Math.PI) / 180;
    // On the floor, with y up. Seen from above, positive angles go counterclockwise
    const b: Vec3 = [Math.cos(radians) * long, 0, -Math.sin(radians) * long];
    const area = LONG * long * Math.sin(radians);
    const zero = at([0, 0, 0]);
    const tips = { a: at([LONG, 0, 0]), b: at(b), c: at([0, area, 0]) };
    const lines = Array.from({ length: SIZE * 4 + 1 }, (_, i) => i / 2 - SIZE).flatMap((x) => [
        [at([x, 0, -SIZE]), at([x, 0, SIZE])],
        [at([-SIZE, 0, x]), at([SIZE, 0, x])]
    ]);
    const sheet = [zero, tips.a, at([LONG + b[0], 0, b[2]]), tips.b];

    return (
        <>
            <div {...props} aria-label="Two arrows on the floor. Turn them with the arrow keys">
                <svg viewBox={`0 0 ${WIDTH} ${HEIGHT}`} className="block w-full border-t">
                    {lines.map(([from, to], i) => (
                        <line key={i} x1={from.x} y1={from.y} x2={to.x} y2={to.y} stroke="var(--border)" />
                    ))}
                    <polygon points={sheet.map(({ x, y }) => `${x},${y}`).join(' ')} fill={C} fillOpacity={0.22} stroke={C} strokeOpacity={0.5} strokeDasharray="4 4" />
                    <Arrow from={zero} to={tips.a} color={A} width={3.5} />
                    <Arrow from={zero} to={tips.b} color={B} width={3.5} />
                    <Arrow from={zero} to={tips.c} color={C} width={4} />
                    <Label at={{ x: tips.a.x + 12, y: tips.a.y + 10 }} color={A}>
                        a
                    </Label>
                    <Label at={{ x: tips.b.x + 12, y: tips.b.y - 10 }} color={B}>
                        b
                    </Label>
                    {Math.abs(area) > 0.1 && (
                        <Label at={{ x: tips.c.x + 30, y: tips.c.y + (area > 0 ? 4 : -4) }} color={C}>
                            a × b
                        </Label>
                    )}
                </svg>
            </div>
            <Controls>
                <Control name={<>Angle of <M>{'\\vb'}</M></>} label="Angle of b" value={angle} text={`${angle}°`} min={-180} max={180} step={5} onChange={setAngle} />
                <Control name={<>Length of <M>{'\\vb'}</M></>} label="Length of b" value={long} text={show(long)} min={0.3} max={1.5} step={0.1} onChange={setLong} />
            </Controls>
            <Readout
                items={[
                    { label: <><M>{'\\lvert \\va \\times \\vb \\rvert'}</M>, its length</>, value: show(Math.abs(area), 2), note: 'The area of the blue shape' },
                    { label: 'Where it points', value: Math.abs(area) < 0.01 ? 'Nowhere' : area > 0 ? 'Up' : 'Down', note: Math.abs(area) < 0.01 ? 'Both arrows are on the same line' : area > 0 ? 'b is to the left of a' : 'b is to the right of a' }
                ]}
            />
        </>
    );
}
