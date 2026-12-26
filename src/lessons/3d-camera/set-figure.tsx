import { useMemo, useState } from 'react';
import { Control, Controls } from '../book/control';
import { A, B } from '../book/handle';
import { Grid, Grip, lengthOf, minus, place, show, type Plane, type Vec2 } from '../book/plane';
import { Readout } from '../book/text';
import { paintPixels, Screen } from '../car/screen';
import { lookAt } from '../space/matrix';
import { drawStage } from '../space/stage';
import { filmSet, FlatCamera, FlatSet, inWorld } from './film-set';

const PLANE: Plane = { width: 360, height: 270, unit: 23, origin: { x: 180, y: 122 } };
const [WIDTH, HEIGHT] = [360, 270];
const FOCAL = 1.9;
const HALF = Math.atan(WIDTH / HEIGHT / FOCAL);

/** A film set from above, and what its camera films. */
export function SetFigure() {
    const [at, setAt] = useState<Vec2>({ x: 4, y: -4.5 });
    const [target, setTarget] = useState<Vec2>({ x: 0, y: 0 });
    const [height, setHeight] = useState(1.8);
    const things = useMemo(() => filmSet(), []);
    const way = minus(target, at);
    const buffers = drawStage(WIDTH, HEIGHT, things, lookAt(inWorld(at, height), inWorld(target, 0.7)), FOCAL);
    const limits = { min: { x: -7, y: -5.5 }, max: { x: 7, y: 4.5 } };
    const aim = place(PLANE, target);
    const from = place(PLANE, at);
    // They never share a place, or it would not look anywhere
    const apart = (to: Vec2, other: Vec2, move: (to: Vec2) => void) => lengthOf(minus(to, other)) > 0.9 && move(to);

    return (
        <>
            <div className="grid border-t sm:grid-cols-2">
                <svg viewBox={`0 0 ${PLANE.width} ${PLANE.height}`} className="block w-full">
                    <Grid plane={PLANE} axes={false} numbers={false} />
                    <FlatCamera plane={PLANE} at={at} angle={Math.atan2(way.y, way.x)} half={HALF} />
                    <FlatSet plane={PLANE} />
                    <line x1={from.x} y1={from.y} x2={aim.x} y2={aim.y} stroke={B} strokeWidth={1.5} strokeDasharray="3 5" />
                    <Grip plane={PLANE} label="What it looks at" at={target} color={B} snap={0.1} {...limits} onMove={(to) => apart(to, at, setTarget)} />
                    <Grip plane={PLANE} label="The camera" at={at} color={A} snap={0.1} {...limits} onMove={(to) => apart(to, target, setAt)} />
                </svg>
                <Screen width={WIDTH} height={HEIGHT} label="What the camera films" className="max-sm:border-t sm:border-l" paint={(context) => paintPixels(context, buffers)} />
            </div>
            <Controls>
                <Control name="Height" label="Height of the camera" value={height} text={`${show(height)} m`} min={0.3} max={8} step={0.1} onChange={setHeight} />
            </Controls>
            <Readout
                items={[
                    { label: 'Where it is', value: <span style={{ color: A }}>{`(${show(at.x)}, ${show(height)}, ${show(-at.y)})`}</span>, note: 'x, y and z, with y up' },
                    { label: 'What it looks at', value: <span style={{ color: B }}>{`(${show(target.x)}, 0.7, ${show(-target.y)})`}</span> },
                    { label: 'What it sees', value: `${Math.round((Math.atan(1 / FOCAL) * 360) / Math.PI)}°`, note: 'From the bottom to the top' }
                ]}
            />
        </>
    );
}
