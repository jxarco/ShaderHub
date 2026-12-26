import { useState } from 'react';
import { Button } from '@/components/ui/button';
import { A, B } from '../book/handle';
import { cross2, Grid, Grip, pair, place, PlaneArrow, show, type Plane, type Vec2 } from '../book/plane';
import { Readout } from '../book/text';
import { FlatCar } from '../car/flat-car';
import { MatrixView } from '../space/matrix-view';
import { flatApply, flatTurn, Placed, STILL, type Flat } from '../space/flat';

const PLANE: Plane = { width: 480, height: 310, unit: 52, origin: { x: 240, y: 166 } };
const LINES = Array.from({ length: 13 }, (_, i) => i - 6);

const PRESETS: { name: string; by: Pick<Flat, 'right' | 'up'> }[] = [
    { name: 'Nothing', by: STILL },
    { name: 'Turn', by: flatTurn(Math.PI / 6) },
    { name: 'Scale', by: { right: { x: 1.5, y: 0 }, up: { x: 0, y: 1.5 } } },
    { name: 'Slant', by: { right: { x: 1, y: 0 }, up: { x: 0.8, y: 1 } } },
    { name: 'Mirror', by: { right: { x: -1, y: 0 }, up: { x: 0, y: 1 } } },
    { name: 'Flatten', by: { right: { x: 1, y: 0.5 }, up: { x: 1, y: 0.5 } } }
];

/** The two columns of a matrix are two arrows, and everything else follows them. */
export function BasisFigure() {
    const [{ right, up }, setBy] = useState<Pick<Flat, 'right' | 'up'>>(PRESETS[1].by);
    const by: Flat = { right, up, move: STILL.move };
    const area = cross2(right, up);
    const line = (from: Vec2, to: Vec2) => {
        const [a, b] = [place(PLANE, flatApply(by, from)), place(PLANE, flatApply(by, to))];
        return `M${a.x.toFixed(1)} ${a.y.toFixed(1)}L${b.x.toFixed(1)} ${b.y.toFixed(1)}`;
    };
    const limits = { min: { x: -3.5, y: -2.5 }, max: { x: 3.5, y: 2.5 } };

    return (
        <>
            <svg viewBox={`0 0 ${PLANE.width} ${PLANE.height}`} className="block w-full border-t">
                <Grid plane={PLANE} numbers={false} />
                <path d={LINES.map((i) => line({ x: i, y: -6 }, { x: i, y: 6 }) + line({ x: -6, y: i }, { x: 6, y: i })).join('')} stroke="var(--view)" strokeWidth={1.25} opacity={0.45} />
                <Placed plane={PLANE} by={by}>
                    <FlatCar side="above" x={0} y={0} scale={0.6} />
                </Placed>
                <PlaneArrow plane={PLANE} to={right} color={A} width={4} held />
                <PlaneArrow plane={PLANE} to={up} color={B} width={4} held />
                <Grip plane={PLANE} label="Where 1 to the right goes" at={right} color={A} snap={0.1} {...limits} onMove={(to) => setBy({ right: to, up })} />
                <Grip plane={PLANE} label="Where 1 up goes" at={up} color={B} snap={0.1} {...limits} onMove={(to) => setBy({ right, up: to })} />
            </svg>
            <div className="flex flex-wrap items-center gap-x-6 gap-y-3 border-t px-5 py-3.5">
                <div className="flex flex-1 flex-wrap gap-2">
                    {PRESETS.map(({ name, by }) => (
                        <Button key={name} variant="outline" onClick={() => setBy({ right: by.right, up: by.up })}>
                            {name}
                        </Button>
                    ))}
                </div>
                <MatrixView rows={[[right.x, up.x], [right.y, up.y]]} label="The matrix" colors={[A, B]} />
            </div>
            <Readout
                items={[
                    { label: 'Where (1, 0) goes', value: <span style={{ color: A }}>{pair(right)}</span>, note: 'The first column' },
                    { label: 'Where (0, 1) goes', value: <span style={{ color: B }}>{pair(up)}</span>, note: 'The second column' },
                    { label: 'Size of each square', value: show(area, 2), note: Math.abs(area) < 0.01 ? 'Nothing. It cannot be undone' : area < 0 ? 'Negative: it is seen in a mirror' : 'The determinant' }
                ]}
            />
        </>
    );
}
