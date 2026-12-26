import { useMemo, useState } from 'react';
import { Control, Controls } from '../book/control';
import { A } from '../book/handle';
import { OnOff } from '../book/on-off';
import { Grid, place, show, type Plane, type Vec2 } from '../book/plane';
import { Readout } from '../book/text';
import { carMesh } from '../car/car';
import { Cone, FlatCar } from '../car/flat-car';
import { paintPixels, Screen } from '../car/screen';
import { lookAt, moveBy, turnAround } from '../space/matrix';
import { coneMesh, floorMesh } from '../space/models';
import { drawStage, type Thing } from '../space/stage';
import { FlatCamera, inWorld, SUN } from './film-set';

const PLANE: Plane = { width: 640, height: 170, unit: 27, origin: { x: 378, y: 85 } };
const [WIDTH, HEIGHT] = [480, 270];
const RADIANS = Math.PI / 180;
/** Half of what it films in height, at the car, when the car has to keep its size. */
const FRAME = 1.7;
const START = 40;
const distanceFor = (fov: number) => FRAME / Math.tan((fov * RADIANS) / 2);
const FAR_CONES: Vec2[] = [-2.6, 0, 2.6].flatMap((y) => [{ x: 4.5, y }, { x: 8.5, y: y * 0.55 }]);

/** The lens of a camera, and a trick of the cinema: to change it while the camera moves. */
export function LensFigure() {
    const [fov, setFov] = useState(START);
    const [follow, setFollow] = useState(false);
    const things = useMemo<Thing[]>(() => {
        const cone = coneMesh(2);
        return [{ mesh: floorMesh(14) }, { mesh: carMesh(), place: turnAround('y', Math.PI / 2) }, ...FAR_CONES.map((at) => ({ mesh: cone, place: moveBy(inWorld(at)) }))];
    }, []);
    const distance = distanceFor(follow ? fov : START);
    const focal = 1 / Math.tan((fov * RADIANS) / 2);
    const at: Vec2 = { x: -distance, y: 0 };
    const buffers = drawStage(WIDTH, HEIGHT, things, lookAt(inWorld(at, 1.5), inWorld({ x: 0, y: 0 }, 0.95)), focal, { sun: SUN });
    const car = place(PLANE, { x: 0, y: 0 });

    return (
        <>
            <svg viewBox={`0 0 ${PLANE.width} ${PLANE.height}`} className="block w-full border-t">
                <Grid plane={PLANE} axes={false} numbers={false} />
                <FlatCamera plane={PLANE} at={at} angle={0} half={Math.atan(WIDTH / HEIGHT / focal)} />
                <FlatCar side="above" x={car.x} y={car.y} scale={PLANE.unit} angle={Math.PI / 2} />
                {FAR_CONES.map((cone, i) => {
                    const { x, y } = place(PLANE, cone);
                    return <Cone key={i} x={x} y={y} scale={PLANE.unit * 1.4} />;
                })}
            </svg>
            <Screen width={WIDTH} height={HEIGHT} label="What the camera films: a car from its side, and cones behind it" paint={(context) => paintPixels(context, buffers)} className="border-t" />
            <Controls>
                <Control name="Field of view" label="Field of view" value={fov} text={`${fov}°`} min={15} max={95} step={1} onChange={setFov} />
                <OnOff on={follow} onChange={setFollow}>
                    Keep the car the same size
                </OnOff>
            </Controls>
            <Readout
                items={[
                    { label: 'Field of view', value: <span style={{ color: A }}>{fov}°</span>, note: 'From the bottom to the top' },
                    { label: 'As the lens of a photo camera', value: `${Math.round(12 * focal)} mm`, note: fov > 60 ? 'Wide angle' : fov > 35 ? 'Close to a normal one' : 'Telephoto' },
                    { label: 'Distance to the car', value: `${show(distance)} m` }
                ]}
            />
        </>
    );
}
