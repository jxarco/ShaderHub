import { useState } from 'react';
import { Control, Controls } from '../book/control';
import { B, C, Handle } from '../book/handle';
import { dot2, Grid, Grip, lengthOf, minus, place, PlaneArrow, read, show, times, towards, type Plane, type Vec2 } from '../book/plane';
import { M, Readout } from '../book/text';
import { Cone, FlatCar } from '../car/flat-car';

const PLANE: Plane = { width: 480, height: 300, unit: 34, origin: { x: 216, y: 150 } };
const FAR = 20;
const NOSE = 2.6;
const RADIANS = Math.PI / 180;

/** What the car can see, with a dot product and without any angle. */
export function ViewFigure() {
    const [angle, setAngle] = useState(15);
    const [cone, setCone] = useState<Vec2>({ x: 4, y: 3 });
    const [view, setView] = useState(80);
    const forward = towards(angle * RADIANS);
    const difference = minus(cone, { x: 0, y: 0 });
    const ahead = dot2(forward, difference);
    const agree = ahead / lengthOf(difference);
    const limit = Math.cos((view / 2) * RADIANS);
    const seen = agree > limit;
    const foot = times(forward, ahead);
    const [center, coneAt, footAt] = [{ x: 0, y: 0 }, cone, foot].map((point) => place(PLANE, point));
    const rays = Array.from({ length: 13 }, (_, i) => place(PLANE, times(towards((angle - view / 2 + (view * i) / 12) * RADIANS), FAR)));
    const side = [90, 135, 180, 225, 270].map((turn) => place(PLANE, times(towards((angle + turn) * RADIANS), FAR)));
    const path = (points: { x: number; y: number }[]) => points.map(({ x, y }) => `${x},${y}`).join(' ');

    return (
        <>
            <svg viewBox={`0 0 ${PLANE.width} ${PLANE.height}`} className="block w-full border-t">
                <polygon points={path(side)} fill="var(--secondary)" />
                <Grid plane={PLANE} axes={false} />
                <polygon points={path([center, ...rays])} fill={B} opacity={seen ? 0.28 : 0.14} />
                <line x1={side[0].x} y1={side[0].y} x2={side[4].x} y2={side[4].y} stroke="var(--muted-foreground)" strokeDasharray="4 5" />
                <line x1={center.x - (forward.x * FAR) * PLANE.unit} y1={center.y + forward.y * FAR * PLANE.unit} x2={center.x + forward.x * FAR * PLANE.unit} y2={center.y - forward.y * FAR * PLANE.unit} stroke="var(--border)" strokeWidth={1.5} />
                <FlatCar side="above" x={center.x} y={center.y} scale={22} angle={angle * RADIANS} />
                <line x1={center.x} y1={center.y} x2={footAt.x} y2={footAt.y} stroke={ahead < 0 ? 'var(--destructive)' : 'var(--foreground)'} strokeWidth={9} strokeLinecap="round" opacity={0.4} />
                <line x1={coneAt.x} y1={coneAt.y} x2={footAt.x} y2={footAt.y} stroke="var(--muted-foreground)" strokeDasharray="3 4" strokeWidth={1.5} />
                <PlaneArrow plane={PLANE} to={cone} color={C} held />
                <PlaneArrow plane={PLANE} to={times(forward, NOSE)} color={B} width={3.5} held />
                <Cone x={coneAt.x} y={coneAt.y} scale={28} />
                <Handle
                    label="Where the car looks"
                    text={`${angle} degrees`}
                    value={angle}
                    min={-180}
                    max={180}
                    at={place(PLANE, times(forward, NOSE))}
                    color={B}
                    onDrag={(point) => {
                        const { x, y } = read(PLANE, point);
                        setAngle(Math.round(Math.atan2(y, x) / RADIANS));
                    }}
                    onStep={(direction) => setAngle(angle + direction * 5)}
                />
                <Grip plane={PLANE} label="The cone" at={cone} color={C} snap={0.1} onMove={(to) => lengthOf(to) > 0.5 && setCone(to)} />
            </svg>
            <Controls>
                <Control name="Field of view" label="Field of view" value={view} text={`${view}°`} min={10} max={180} step={2} onChange={setView} />
            </Controls>
            <Readout
                items={[
                    { label: <><M>{'\\vb \\cdot \\vc'}</M>, meters ahead</>, value: <span className={ahead < 0 ? 'text-destructive' : undefined}>{show(ahead)} m</span>, note: ahead < 0 ? 'Negative: it is behind' : 'Positive: it is in front' },
                    { label: <><M>{'\\vb \\cdot \\vc / \\lvert \\vc \\rvert'}</M>, how much they agree</>, value: show(agree, 2), note: 'From -1 to 1' },
                    { label: 'Does it see the cone?', value: seen ? 'Yes' : 'No', note: `${show(agree, 2)} ${seen ? '>' : '<'} ${show(limit, 2)}, the limit of this view` }
                ]}
            />
        </>
    );
}
