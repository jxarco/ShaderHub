import { useMemo, useState } from 'react';
import { Choice } from '../book/choice';
import { Controls } from '../book/control';
import { Readout } from '../book/text';
import { carMesh } from '../car/car';
import type { Vec3 } from '../car/raster';
import { paintPixels, Screen, useTurn, VIEW } from '../car/screen';
import { SpaceArrows, X, Y, Z } from '../space/arrows';
import { orbit } from '../space/matrix';
import { floorMesh } from '../space/models';
import { drawStage } from '../space/stage';

const [WIDTH, HEIGHT] = [480, 270];
const FOCAL = 2.7;

/** From the car: its front, up and its right side. */
const [FRONT, BACK, UP, RIGHT, LEFT]: Vec3[] = [
    [1, 0, 0],
    [-1, 0, 0],
    [0, 1, 0],
    [0, 0, 1],
    [0, 0, -1]
];

const PROGRAMS: { name: string; axes: [Vec3, Vec3, Vec3]; up: string; front: string; hand: string; unit: string }[] = [
    { name: 'Unity', axes: [RIGHT, UP, FRONT], up: 'Y', front: '+Z', hand: 'Left', unit: '1 meter' },
    { name: 'Unreal', axes: [FRONT, RIGHT, UP], up: 'Z', front: '+X', hand: 'Left', unit: '1 centimeter' },
    { name: 'Blender', axes: [LEFT, BACK, UP], up: 'Z', front: '-Y', hand: 'Right', unit: '1 meter' },
    { name: 'glTF and Three.js', axes: [LEFT, UP, FRONT], up: 'Y', front: '+Z', hand: 'Right', unit: '1 meter' }
];

/** The same car, and what each program calls x, y and z. */
export function AxesFigure() {
    const [chosen, setChosen] = useState(0);
    const { turn, props } = useTurn();
    const [car, floor] = useMemo(() => [carMesh(), floorMesh(4)], []);
    const { axes, up, front, hand, unit } = PROGRAMS[chosen];
    const viewpoint = orbit(turn.yaw - VIEW.yaw + 0.65, Math.max(0.08, turn.pitch + 0.1), 10, [0.3, 0.6, 0]);
    const buffers = drawStage(WIDTH, HEIGHT, [{ mesh: floor }, { mesh: car }], viewpoint, FOCAL);
    const from: Vec3 = [0, 0.75, 0];
    const arrows = axes.map((axis, i) => ({ from, to: axis.map((value, j) => from[j] + value * (j === 0 ? 3 : 2)) as Vec3, color: [X, Y, Z][i], name: 'xyz'[i] }));

    return (
        <>
            <div {...props}>
                <Screen width={WIDTH} height={HEIGHT} label="The car, with the axes of this program" paint={(context) => paintPixels(context, buffers)}>
                    <SpaceArrows arrows={arrows} viewpoint={viewpoint} focal={FOCAL} width={WIDTH} height={HEIGHT} />
                </Screen>
            </div>
            <Controls>
                <Choice label="Program" options={PROGRAMS.map(({ name }, i) => ({ value: i, name }))} value={chosen} onChange={setChosen} />
            </Controls>
            <Readout
                items={[
                    { label: 'What is up', value: up },
                    { label: 'What is the front', value: front, note: 'Of a model that looks forward' },
                    { label: 'Which hand', value: hand },
                    { label: 'What 1 is', value: unit }
                ]}
            />
        </>
    );
}
