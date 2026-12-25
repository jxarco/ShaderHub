import { useMemo, useState } from 'react';
import { OnOff } from '../book/on-off';
import { show } from '../book/plane';
import { M, Readout } from '../book/text';
import { carMesh } from '../car/car';
import { findEdges } from '../car/edges';
import { cross, normalize, render, subtract, toScreen, toView, type Point2, type Vec3 } from '../car/raster';
import { paintPixels, Screen, useTurn, VIEW } from '../car/screen';

const [WIDTH, HEIGHT] = [960, 600];
/** Over the car, which is always dark around. */
const [ALONG, OTHER, OUT] = ['#a9a7ff', '#ffe08a', '#7ce0ff'];
const list = (vector: Vec3) => vector.map((value) => show(value, 2)).join(', ');

function paintArrow(context: CanvasRenderingContext2D, from: Point2, to: Point2, color: string) {
    const length = Math.hypot(to.x - from.x, to.y - from.y);
    if (length < 2) return;
    const [ux, uy] = [(to.x - from.x) / length, (to.y - from.y) / length];
    const head = Math.min(length, 24);
    const base = { x: to.x - ux * head, y: to.y - uy * head };
    for (const [style, width] of [
        ['#17181d', 12],
        [color, 6]
    ] as const) {
        context.strokeStyle = style;
        context.fillStyle = style;
        context.lineWidth = width;
        context.lineCap = 'round';
        context.beginPath();
        context.moveTo(from.x, from.y);
        context.lineTo(base.x, base.y);
        context.stroke();
        context.beginPath();
        context.moveTo(to.x, to.y);
        context.lineTo(base.x - uy * 10, base.y + ux * 10);
        context.lineTo(base.x + uy * 10, base.y - ux * 10);
        context.closePath();
        if (width > 6) {
            context.lineWidth = 6;
            context.stroke();
        }
        context.fill();
    }
}

/** The normal of any triangle of the car, from two of its sides. */
export function NormalFigure() {
    const [picked, setPicked] = useState(92);
    const [swapped, setSwapped] = useState(false);
    const car = useMemo(() => carMesh(), []);
    const { turn, props } = useTurn((x, y) => {
        const triangle = buffers.triangle[Math.floor(y * buffers.height) * buffers.width + Math.floor(x * buffers.width)];
        if (triangle >= 0) setPicked(triangle);
    });
    const { yaw, pitch } = turn;
    const buffers = useMemo(() => render(WIDTH / 2, HEIGHT / 2, car, { ...VIEW, yaw, pitch }), [car, yaw, pitch]);
    const edges = useMemo(() => findEdges(car, buffers, { ...VIEW, yaw, pitch }, WIDTH, HEIGHT), [car, buffers, yaw, pitch]);

    const corners = car.triangles[picked].map((i) => car.vertices[i]);
    const [first, second] = swapped ? [corners[2], corners[1]] : [corners[1], corners[2]];
    const [a, b] = [subtract(first, corners[0]), subtract(second, corners[0])];
    const normal = normalize(cross(a, b));
    const middle = [0, 1, 2].map((axis) => (corners[0][axis] + corners[1][axis] + corners[2][axis]) / 3) as Vec3;
    const at = (point: Vec3) => toScreen(toView(point, { ...VIEW, yaw, pitch }), VIEW.focal, WIDTH, HEIGHT);

    return (
        <>
            <div {...props}>
                <Screen
                    width={WIDTH}
                    height={HEIGHT}
                    label="The car, with the normal of one of its triangles"
                    paint={(context) => {
                        paintPixels(context, buffers);
                        context.strokeStyle = 'rgb(255 255 255 / 0.35)';
                        context.lineWidth = 1.2;
                        context.beginPath();
                        for (const [from, to] of edges) {
                            context.moveTo(from.x, from.y);
                            context.lineTo(to.x, to.y);
                        }
                        context.stroke();
                        context.beginPath();
                        corners.map(at).forEach(({ x, y }, i) => (i ? context.lineTo(x, y) : context.moveTo(x, y)));
                        context.closePath();
                        context.fillStyle = 'rgb(255 255 255 / 0.4)';
                        context.fill();
                        paintArrow(context, at(corners[0]), at(first), ALONG);
                        paintArrow(context, at(corners[0]), at(second), OTHER);
                        paintArrow(context, at(middle), at([middle[0] + normal[0] * 0.75, middle[1] + normal[1] * 0.75, middle[2] + normal[2] * 0.75]), OUT);
                    }}
                />
            </div>
            <div className="flex flex-wrap gap-2 border-t px-5 py-3.5">
                <OnOff on={swapped} onChange={setSwapped}>
                    Swap both sides
                </OnOff>
            </div>
            <Readout
                items={[
                    { label: <><M>{'\\va'}</M>, one side (violet)</>, value: <span className="text-sm">{list(a)}</span>, note: 'A corner minus another' },
                    { label: <><M>{'\\vb'}</M>, another side (yellow)</>, value: <span className="text-sm">{list(b)}</span>, note: 'From the same corner' },
                    { label: 'Its normal (blue)', value: <span className="text-sm">{list(normal)}</span>, note: swapped ? 'It points into the car' : 'It points out of the car' }
                ]}
            />
        </>
    );
}
