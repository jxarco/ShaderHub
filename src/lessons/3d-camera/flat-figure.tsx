import { useMemo, useState } from 'react';
import { Button } from '@/components/ui/button';
import { Control, Controls } from '../book/control';
import { show } from '../book/plane';
import { Readout } from '../book/text';
import { carMesh } from '../car/car';
import { paintPixels, Screen, useTurn, VIEW } from '../car/screen';
import { moveBy, orbit, seenFrom } from '../space/matrix';
import { floorMesh } from '../space/models';
import { drawStage, type Thing } from '../space/stage';

const [WIDTH, HEIGHT] = [480, 290];
/** Half of what it films in height, at the car in the middle. */
const FRAME = 3.9;
/** So little that nobody could tell it from zero. */
const ALMOST_ZERO = 0.05;
const ROW = [-3, 0, 3];

/** From a normal lens to one so long that perspective disappears. */
export function FlatFigure() {
    const [fov, setFov] = useState(55);
    const { turn, props } = useTurn();
    const things = useMemo<Thing[]>(() => {
        const car = carMesh();
        return [{ mesh: floorMesh(6) }, ...ROW.map((z) => ({ mesh: car, place: moveBy([0, 0, z]) }))];
    }, []);
    const angle = (Math.max(fov, ALMOST_ZERO) * Math.PI) / 180;
    const distance = FRAME / Math.tan(angle / 2);
    const viewpoint = orbit(turn.yaw - VIEW.yaw + 0.78, Math.max(0.1, turn.pitch + 0.3), distance, [0, 0.5, 0]);
    const buffers = drawStage(WIDTH, HEIGHT, things, viewpoint, 1 / Math.tan(angle / 2));
    const [first, last] = ROW.map((z) => seenFrom(viewpoint)([0, 0.7, z])[2]).sort((a, b) => a - b).filter((_, i) => i !== 1);

    return (
        <>
            <div {...props}>
                <Screen width={WIDTH} height={HEIGHT} label="Three equal cars in a row" paint={(context) => paintPixels(context, buffers)} />
            </div>
            <Controls>
                <Control name="Field of view" label="Field of view" value={fov} text={fov ? `${fov}°` : 'none'} min={0} max={80} step={1} onChange={setFov} />
                <div className="flex gap-2">
                    <Button variant="outline" onClick={() => setFov(55)}>
                        Perspective
                    </Button>
                    <Button variant="outline" onClick={() => setFov(0)}>
                        Orthographic
                    </Button>
                </div>
            </Controls>
            <Readout
                items={[
                    { label: 'Distance to the camera', value: fov ? `${show(distance, distance < 100 ? 1 : 0)} m` : 'It does not matter' },
                    { label: 'The last car, next to the first', value: `${Math.round((first / last) * 100)}%`, note: fov ? 'Of its size in the picture' : 'All of them are the same' }
                ]}
            />
        </>
    );
}
