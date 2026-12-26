import { useMemo, useState } from 'react';
import { Button } from '@/components/ui/button';
import { Control, Controls } from '../book/control';
import { Readout } from '../book/text';
import { carMesh } from '../car/car';
import type { Vec3 } from '../car/raster';
import { paintPixels, Screen, useTurn, VIEW } from '../car/screen';
import { SpaceArrows, X, Y, Z, type SpaceArrow } from '../space/arrows';
import { apply, moveBy, multiply, orbit, turnAround, type Axis, type Matrix } from '../space/matrix';
import { drawStage } from '../space/stage';

const [WIDTH, HEIGHT] = [480, 300];
const FOCAL = 2.6;
const RADIANS = Math.PI / 180;
/** Around its middle, and not around its wheels. */
const CENTER = moveBy([0, -0.7, 0]);

/** From the last one to happen to the first. */
const TURNS: { name: string; axis: Axis; color: string; text: string; arrow: Vec3 }[] = [
    { name: 'Yaw', axis: 'y', color: Y, text: 'Left and right', arrow: [0, 2.1, 0] },
    { name: 'Pitch', axis: 'z', color: Z, text: 'Nose up and down', arrow: [0, 0, 2.1] },
    { name: 'Roll', axis: 'x', color: X, text: 'Around its nose', arrow: [3, 0, 0] }
];

/** Three angles, and what is left of them when two of the axes become the same. */
export function AnglesFigure() {
    const [angles, setAngles] = useState([30, 20, 0]);
    const { turn, props } = useTurn();
    const car = useMemo(() => carMesh(), []);
    const matrices: Matrix[] = TURNS.map(({ axis }, i) => turnAround(axis, angles[i] * RADIANS));
    const viewpoint = orbit(turn.yaw - VIEW.yaw + 0.5, turn.pitch, 10, [0, 0, 0]);
    const buffers = drawStage(WIDTH, HEIGHT, [{ mesh: car, place: multiply(...matrices, CENTER) }], viewpoint, FOCAL);
    // Each axis has been turned by the ones that hold it
    const arrows = TURNS.map(({ arrow, color, name }, i): SpaceArrow => ({ from: [0, 0, 0], to: i ? apply(multiply(...matrices.slice(0, i)), arrow) : arrow, color, name }));
    const locked = Math.abs(Math.abs(angles[1]) - 90) < 4;

    return (
        <>
            <div {...props}>
                <Screen width={WIDTH} height={HEIGHT} label="A car in the air, with its three axes" paint={(context) => paintPixels(context, buffers)}>
                    <SpaceArrows arrows={arrows} viewpoint={viewpoint} focal={FOCAL} width={WIDTH} height={HEIGHT} />
                </Screen>
            </div>
            <Controls>
                {TURNS.map(({ name }, i) => (
                    <Control key={name} name={name} label={name} value={angles[i]} text={`${angles[i]}°`} min={i === 1 ? -90 : -180} max={i === 1 ? 90 : 180} step={2} onChange={(to) => setAngles(angles.map((old, j) => (j === i ? to : old)))} />
                ))}
                <div className="flex flex-wrap gap-2">
                    <Button variant="outline" onClick={() => setAngles([30, 90, 0])}>
                        Nose straight up
                    </Button>
                    <Button variant="outline" onClick={() => setAngles([0, 0, 0])}>
                        All to zero
                    </Button>
                </div>
            </Controls>
            <Readout
                items={[
                    ...TURNS.map(({ name, text }, i) => ({ label: name, value: `${angles[i]}°`, note: text })),
                    { label: 'Different ways to turn', value: locked ? 'Two' : 'Three', note: locked ? 'Yaw and roll now do the same' : 'Each slider does its own thing' }
                ]}
            />
        </>
    );
}
