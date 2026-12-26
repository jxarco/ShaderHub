import { useMemo, useState } from 'react';
import { Control, Controls } from '../book/control';
import { show } from '../book/plane';
import { Readout } from '../book/text';
import { carMesh } from '../car/car';
import { paintPixels, Screen, useTurn, VIEW } from '../car/screen';
import { apply, moveBy, multiply, orbit, scaleBy, turnAround } from '../space/matrix';
import { MatrixView } from '../space/matrix-view';
import { floorMesh } from '../space/models';
import { drawStage } from '../space/stage';

const [WIDTH, HEIGHT] = [480, 270];
const FOCAL = 2.6;

/** A car with hundreds of vertices, and the sixteen numbers that place all of them. */
export function TableFigure() {
    const [move, setMove] = useState(1.5);
    const [angle, setAngle] = useState(40);
    const [size, setSize] = useState(1);
    const { turn, props } = useTurn();
    const [car, floor] = useMemo(() => [carMesh(), floorMesh(5)], []);
    const matrix = multiply(moveBy([move, 0, 0]), turnAround('y', (angle * Math.PI) / 180), scaleBy(size));
    const corner = car.vertices[car.vertices.length - 1];
    const buffers = drawStage(WIDTH, HEIGHT, [{ mesh: floor }, { mesh: car, place: matrix }], orbit(turn.yaw - VIEW.yaw + 0.5, Math.max(0.08, turn.pitch + 0.12), 11, [0, 0.5, 0]), FOCAL);
    const numbers = (values: number[]) => `(${values.map((value) => show(value, 1)).join(', ')})`;

    return (
        <>
            <div {...props}>
                <Screen width={WIDTH} height={HEIGHT} label="A car on a tiled floor" paint={(context) => paintPixels(context, buffers)} />
            </div>
            <Controls>
                <div className="grid min-w-60 flex-1 gap-3.5">
                    <Control name="Move" label="Move" value={move} text={`${show(move)} m`} min={-3} max={3} step={0.1} onChange={setMove} />
                    <Control name="Turn" label="Turn" value={angle} text={`${angle}°`} min={-180} max={180} step={2} onChange={setAngle} />
                    <Control name="Scale" label="Scale" value={size} text={`× ${show(size)}`} min={0.3} max={1.8} step={0.1} onChange={setSize} />
                </div>
                <MatrixView rows={matrix} label="The matrix of the car" className="mx-auto" />
            </Controls>
            <Readout
                items={[
                    { label: 'Vertices of the car', value: car.vertices.length, note: 'None of them has changed in the model' },
                    { label: 'The last one, in the model', value: <span className="text-sm">{numbers(corner)}</span> },
                    { label: 'The same one, in the world', value: <span className="text-sm">{numbers(apply(matrix, corner))}</span>, note: 'The table times that vertex' }
                ]}
            />
        </>
    );
}
