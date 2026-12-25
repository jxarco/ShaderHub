import { useEffect, useMemo, useRef, useState } from 'react';
import { Button } from '@/components/ui/button';
import { Handle } from '../book/handle';
import { Readout } from '../book/text';
import { carMesh } from '../car/car';
import { render, shade, type Vec3 } from '../car/raster';
import { css, paintPixels, Screen, VIEW } from '../car/screen';
import { paintGrid } from './stages';

const [WIDTH, HEIGHT] = [56, 35];
const CELL = 20;
/** What a step takes in the figure. In a real GPU it is less than a millionth of a second. */
const STEP_TIME = 1000 / 60;
const show = (values: number[]) => values.map((value) => value.toFixed(2)).join(', ');

/** The same program in every fragment, with one worker or with many. */
export function ShadeFigure() {
    const car = useMemo(() => carMesh(), []);
    const buffers = useMemo(() => render(WIDTH, HEIGHT, car, VIEW), [car]);
    const fragments = useMemo(() => [...buffers.triangle.keys()].filter((i) => buffers.triangle[i] >= 0), [buffers]);
    const [run, setRun] = useState({ workers: fragments.length, steps: 1 });
    const [probe, setProbe] = useState({ x: 33, y: 20 });
    const frame = useRef(0);
    useEffect(() => () => cancelAnimationFrame(frame.current), []);

    const start = (workers: number) => {
        cancelAnimationFrame(frame.current);
        const total = Math.ceil(fragments.length / workers);
        const from = performance.now();
        const next = (now: number) => {
            const steps = Math.min(total, Math.max(0, Math.floor((now - from) / STEP_TIME)));
            setRun({ workers, steps });
            if (steps < total) frame.current = requestAnimationFrame(next);
        };
        setRun({ workers, steps: 0 });
        frame.current = requestAnimationFrame(next);
    };
    const done = Math.min(fragments.length, run.steps * run.workers);

    const i = probe.y * WIDTH + probe.x;
    const triangle = buffers.triangle[i];
    const paint: Vec3 | null = triangle >= 0 ? car.colors[triangle] : null;
    const light = buffers.light[i];
    const color = paint && (shade(paint, light).map((value) => Math.min(1, value)) as Vec3);
    const move = (x: number, y: number) => setProbe({ x: Math.min(WIDTH - 1, Math.max(0, Math.floor(x))), y: Math.min(HEIGHT - 1, Math.max(0, Math.floor(y))) });

    return (
        <>
            <Screen
                width={WIDTH * CELL}
                height={HEIGHT * CELL}
                label="The car on a grid of big pixels"
                className="border-t"
                paint={(context) => {
                    const pixels = new Uint8ClampedArray(buffers.color);
                    for (const i of fragments.slice(done)) pixels.set([92, 95, 106], i * 4);
                    paintPixels(context, { width: WIDTH, height: HEIGHT, color: pixels });
                    paintGrid(context, WIDTH, HEIGHT);
                }}
            >
                <svg viewBox={`0 0 ${WIDTH} ${HEIGHT}`} className="pointer-events-none absolute inset-0 size-full">
                    <rect x={probe.x} y={probe.y} width={1} height={1} fill="none" stroke="#ffffff" strokeWidth={0.16} />
                    <g className="pointer-events-auto">
                        <Handle label="Fragment to look at" text={`Column ${probe.x}, row ${probe.y}`} value={i} min={0} max={WIDTH * HEIGHT - 1} at={{ x: probe.x + 1.9, y: probe.y + 1.9 }} scale={0.1} color="#17181d" onDrag={({ x, y }) => move(x - 1.4, y - 1.4)} onStep={(direction) => move(probe.x + direction, probe.y)} />
                    </g>
                </svg>
            </Screen>
            <div className="flex flex-wrap items-center gap-2 border-t px-5 py-3.5">
                <span className="mr-1 text-sm">Draw it with</span>
                {[1, 16, fragments.length].map((workers) => (
                    <Button key={workers} variant="outline" onClick={() => start(workers)}>
                        {workers === 1 ? '1 worker' : workers === fragments.length ? 'One worker for each' : `${workers} workers`}
                    </Button>
                ))}
                <span className="font-mono text-sm tabular-nums sm:ml-auto">
                    {done} of {fragments.length} in {run.steps} {run.steps === 1 ? 'step' : 'steps'}
                </span>
            </div>
            <Readout
                items={
                    paint && color
                        ? [
                              { label: 'In: paint', value: <Swatch color={paint} />, note: show(paint) },
                              { label: 'In: light that it gets', value: light.toFixed(2), note: 'From where its surface faces' },
                              { label: 'Out: paint × light', value: <Swatch color={color} />, note: show(color) }
                          ]
                        : [{ label: 'This pixel', value: 'No fragment', note: 'No triangle touches it, so the program does not run here. It keeps the color of the background.' }]
                }
            />
        </>
    );
}

const Swatch = ({ color }: { color: Vec3 }) => <span className="my-0.5 block h-5 w-14 rounded-sm border" style={{ backgroundColor: css(color) }} />;
