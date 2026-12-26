import { useMemo, useState } from 'react';
import { B, C, Handle, Label } from '../book/handle';
import { clamp, Grid, place, read, show, type Plane, type Vec2 } from '../book/plane';
import { Readout } from '../book/text';
import { carMesh } from '../car/car';
import { covered } from '../car/raster';
import { Cone, FlatCar } from '../car/flat-car';
import { paintPixels, Screen } from '../car/screen';
import { lookAt, moveBy, turnAround } from '../space/matrix';
import { coneMesh, floorMesh } from '../space/models';
import { drawStage, type Thing } from '../space/stage';
import { FlatCamera, inWorld, SUN } from './film-set';

const PLANE: Plane = { width: 640, height: 190, unit: 32, origin: { x: 270, y: 95 } };
const [WIDTH, HEIGHT] = [480, 270];
const FOCAL = 2.5;
const EYE: Vec2 = { x: -7, y: 0 };
const TURN = 0.65;
const FAR_CONES: Vec2[] = [
    { x: 3.5, y: 2.3 },
    { x: 6, y: -2 },
    { x: 9, y: 1.5 }
];
const [CLOSEST, FURTHEST] = [0.5, 17.5];

/** Everything out of the two planes is cut. */
export function PlanesFigure() {
    const [near, setNear] = useState(1);
    const [far, setFar] = useState(14);
    const things = useMemo<Thing[]>(() => {
        const cone = coneMesh(1.2);
        return [{ mesh: floorMesh(12) }, { mesh: carMesh(), place: turnAround('y', TURN) }, ...FAR_CONES.map((at) => ({ mesh: cone, place: moveBy(inWorld(at)) }))];
    }, []);
    const buffers = drawStage(WIDTH, HEIGHT, things, lookAt(inWorld(EYE, 1.7), inWorld({ x: 0, y: 0 }, 0.6)), FOCAL, { near, far, sun: SUN });
    const car = place(PLANE, { x: 0, y: 0 });
    const handle = (name: string, value: number, min: number, max: number, color: string, set: (to: number) => void) => {
        const at = place(PLANE, { x: EYE.x + value, y: 0 });
        const move = (to: number) => set(clamp(Math.round(to * 10) / 10, min, max));
        return (
            <>
                <Label at={{ x: at.x, y: 14 }} color={color}>
                    {name.toLowerCase()}
                </Label>
                <line x1={at.x} y1={24} x2={at.x} y2={PLANE.height - 8} stroke={color} strokeWidth={3} strokeLinecap="round" />
                <Handle label={`${name} plane`} text={`${show(value)} meters`} value={value} min={min} max={max} at={at} color={color} onDrag={(to) => move(read(PLANE, to).x - EYE.x)} onStep={(direction) => move(value + direction * 0.2)} />
            </>
        );
    };

    return (
        <>
            <svg viewBox={`0 0 ${PLANE.width} ${PLANE.height}`} className="block w-full border-t">
                <Grid plane={PLANE} axes={false} numbers={false} />
                <FlatCamera plane={PLANE} at={EYE} angle={0} half={Math.atan(WIDTH / HEIGHT / FOCAL)} near={near} far={far} />
                <FlatCar side="above" x={car.x} y={car.y} scale={PLANE.unit} angle={TURN} />
                {FAR_CONES.map((cone, i) => {
                    const { x, y } = place(PLANE, cone);
                    return <Cone key={i} x={x} y={y} scale={PLANE.unit * 1.4} />;
                })}
                {handle('Near', near, CLOSEST, far - 0.5, B, setNear)}
                {handle('Far', far, near + 0.5, FURTHEST, C, setFar)}
            </svg>
            <Screen width={WIDTH} height={HEIGHT} label="What the camera sees between its two planes" paint={(context) => paintPixels(context, buffers)} className="border-t" />
            <Readout
                items={[
                    { label: 'Near', value: <span style={{ color: B }}>{show(near)} m</span>, note: 'Closer than this, nothing is drawn' },
                    { label: 'Far', value: <span style={{ color: C }}>{show(far)} m</span>, note: 'Further than this, neither' },
                    { label: 'Pixels with something', value: `${Math.round((covered(buffers) / (WIDTH * HEIGHT)) * 100)}%` }
                ]}
            />
        </>
    );
}
