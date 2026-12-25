import { useMemo, useState } from 'react';
import { Slider } from '@/components/ui/slider';
import { Readout } from '../book/text';
import { carMesh } from './car';
import { render, toScreen, toView, type Buffers, type Camera, type Mesh, type Point2 } from './raster';
import { paintPixels, Screen, useTurn, VIEW } from './screen';

const [WIDTH, HEIGHT] = [960, 600];
/** How long each piece of an edge is, in pixels. */
const PIECE = 6;
const PICKED = '#8f8cff';
const CORNERS = ['A', 'B', 'C'];

/** The pieces of the edges that nothing covers. They ask the depth buffer, as the last part of the lesson explains. */
function findEdges({ vertices, triangles }: Mesh, buffers: Buffers, camera: Camera) {
    const view = vertices.map((vertex) => toView(vertex, camera));
    const at = view.map((vertex) => toScreen(vertex, camera.focal, WIDTH, HEIGHT));
    const pieces: [Point2, Point2][] = [];
    const done = new Set<string>();
    for (const i of new Set(buffers.triangle)) {
        if (i < 0) continue;
        triangles[i].forEach((a, corner) => {
            const b = triangles[i][(corner + 1) % 3];
            const name = `${Math.min(a, b)}-${Math.max(a, b)}`;
            if (done.has(name)) return;
            done.add(name);
            const count = Math.ceil(Math.hypot(at[a].x - at[b].x, at[a].y - at[b].y) / PIECE);
            const along = (t: number) => ({ x: at[a].x + (at[b].x - at[a].x) * t, y: at[a].y + (at[b].y - at[a].y) * t });
            for (let piece = 0; piece < count; piece++) {
                const t = (piece + 0.5) / count;
                const { x, y } = along(t);
                const depth = 1 / ((1 - t) / view[a][2] + t / view[b][2]);
                const pixel = Math.floor((y / HEIGHT) * buffers.height) * buffers.width + Math.floor((x / WIDTH) * buffers.width);
                if (depth <= (buffers.depth[pixel] ?? Infinity) + 0.05) pieces.push([along(piece / count), along((piece + 1) / count)]);
            }
        });
    }
    return pieces;
}

/** What is inside of a model: the triangle that you click, and its three vertices. */
export function MeshFigure() {
    const [sides, setSides] = useState(12);
    const [picked, setPicked] = useState(76);
    const car = useMemo(() => carMesh(sides), [sides]);
    const { turn, props } = useTurn((x, y) => {
        const triangle = buffers.triangle[Math.floor(y * buffers.height) * buffers.width + Math.floor(x * buffers.width)];
        if (triangle >= 0) setPicked(triangle);
    });
    const { yaw, pitch } = turn;
    const buffers = useMemo(() => render(WIDTH / 2, HEIGHT / 2, car, { ...VIEW, yaw, pitch }), [car, yaw, pitch]);

    const triangle = Math.min(picked, car.triangles.length - 1);
    const corners = car.triangles[triangle];
    const at = car.vertices.map((vertex) => toScreen(toView(vertex, { ...VIEW, yaw, pitch }), VIEW.focal, WIDTH, HEIGHT));
    const edgesInSight = useMemo(() => findEdges(car, buffers, { ...VIEW, yaw, pitch }), [car, buffers, yaw, pitch]);

    return (
        <>
            <div {...props}>
                <Screen
                    width={WIDTH}
                    height={HEIGHT}
                    label="The car, with the edges of its triangles"
                    paint={(context) => {
                        paintPixels(context, buffers);
                        const path = (corners: number[]) => {
                            corners.forEach((i, j) => (j ? context.lineTo(at[i].x, at[i].y) : context.moveTo(at[i].x, at[i].y)));
                            context.closePath();
                        };
                        context.strokeStyle = 'rgb(255 255 255 / 0.55)';
                        context.lineWidth = 1.2;
                        context.beginPath();
                        for (const [from, to] of edgesInSight) {
                            context.moveTo(from.x, from.y);
                            context.lineTo(to.x, to.y);
                        }
                        context.stroke();

                        context.beginPath();
                        path(corners);
                        context.fillStyle = `${PICKED}aa`;
                        context.fill();
                        context.strokeStyle = PICKED;
                        context.lineWidth = 4;
                        context.stroke();
                        const middle = { x: (at[corners[0]].x + at[corners[1]].x + at[corners[2]].x) / 3, y: (at[corners[0]].y + at[corners[1]].y + at[corners[2]].y) / 3 };
                        context.font = '600 24px system-ui';
                        context.textAlign = 'center';
                        context.textBaseline = 'middle';
                        corners.forEach((i, j) => {
                            const { x, y } = at[i];
                            const away = Math.hypot(x - middle.x, y - middle.y) || 1;
                            context.beginPath();
                            context.arc(x, y, 7, 0, Math.PI * 2);
                            context.fillStyle = '#ffffff';
                            context.fill();
                            const [left, top] = [x + ((x - middle.x) / away) * 26, y + ((y - middle.y) / away) * 26];
                            context.strokeStyle = '#17181d';
                            context.lineWidth = 6;
                            context.strokeText(CORNERS[j], left, top);
                            context.fillText(CORNERS[j], left, top);
                        });
                    }}
                />
            </div>
            <div className="grid border-t sm:grid-cols-2">
                <table className="mb-3 w-full self-start text-left text-sm">
                    <caption className="px-5 pt-3.5 pb-1.5 text-left text-xs text-muted-foreground">The triangle that you picked, number {triangle}</caption>
                    <thead className="text-xs text-muted-foreground">
                        <tr>
                            <th className="py-1 pl-5 font-normal">Vertex</th>
                            {['x', 'y', 'z'].map((axis) => (
                                <th key={axis} className="py-1 pr-5 text-right font-normal">
                                    {axis}
                                </th>
                            ))}
                        </tr>
                    </thead>
                    <tbody className="font-mono tabular-nums">
                        {corners.map((i, j) => (
                            <tr key={j}>
                                <td className="py-1 pl-5">
                                    <span className="font-semibold">{CORNERS[j]}</span> <span className="text-muted-foreground">#{i}</span>
                                </td>
                                {car.vertices[i].map((value, axis) => (
                                    <td key={axis} className="py-1 pr-5 text-right">
                                        {(Math.abs(value) < 0.005 ? 0 : value).toFixed(2)}
                                    </td>
                                ))}
                            </tr>
                        ))}
                    </tbody>
                </table>
                <div className="flex flex-col justify-center gap-3 px-5 py-4 text-sm max-sm:border-t sm:border-l">
                    <span className="flex justify-between">
                        Sides of each wheel <span className="font-mono tabular-nums">{sides}</span>
                    </span>
                    <Slider aria-label="Sides of each wheel" min={3} max={40} step={1} value={[sides]} onValueChange={([to]) => setSides(to)} />
                </div>
            </div>
            <Readout
                items={[
                    { label: 'Vertices', value: car.vertices.length, note: 'Three numbers each' },
                    { label: 'Triangles', value: car.triangles.length, note: 'Three vertices each' },
                    { label: 'If they did not share vertices', value: car.triangles.length * 3, note: 'Positions to store' }
                ]}
            />
        </>
    );
}
