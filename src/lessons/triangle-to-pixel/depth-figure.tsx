import { useMemo, useState } from 'react';
import { Slider } from '@/components/ui/slider';
import { Handle } from '../book/handle';
import { OnOff } from '../book/on-off';
import { BLUE, carMesh } from '../car/car';
import { createBuffers, draw, type Buffers, type Camera, type Vec3 } from '../car/raster';
import { paintPixels, Screen, VIEW } from '../car/screen';
import { grayOf } from './stages';

const [WIDTH, HEIGHT] = [160, 110];
const CAMERA: Camera = { ...VIEW, pitch: 0.32, distance: 8, focal: 3.5 };
const FAR = 3.2;

/** To the right of the orange car, and as far behind it as you say. */
const behind = (meters: number): Vec3 => [Math.sin(CAMERA.yaw) * meters + 0.55 * Math.cos(CAMERA.yaw), 0, -Math.cos(CAMERA.yaw) * meters + 0.55 * Math.sin(CAMERA.yaw)];

/** Two cars in the same picture, and the buffer that decides who is seen. */
export function DepthFigure() {
    const [meters, setMeters] = useState(2.2);
    const [test, setTest] = useState(true);
    const [blueLast, setBlueLast] = useState(true);
    const [probe, setProbe] = useState({ x: 82, y: 48 });
    const cars = useMemo(() => ({ orange: carMesh(), blue: carMesh(12, BLUE) }), []);

    const { both, alone } = useMemo(() => {
        const orange = (buffers: Buffers, depthTest: boolean) => draw(buffers, cars.orange, CAMERA, { depthTest });
        const blue = (buffers: Buffers, depthTest: boolean) => draw(buffers, cars.blue, CAMERA, { offset: behind(meters), depthTest });
        const both = createBuffers(WIDTH, HEIGHT);
        for (const car of blueLast ? [orange, blue] : [blue, orange]) car(both, test);
        return { both, alone: { orange: orange(createBuffers(WIDTH, HEIGHT), true).depth, blue: blue(createBuffers(WIDTH, HEIGHT), true).depth } };
    }, [cars, meters, test, blueLast]);

    const i = probe.y * WIDTH + probe.x;
    const order = (['orange', 'blue'] as const).toSorted((a) => (a === 'orange') === blueLast ? -1 : 1);
    // What happens at that pixel, one car after the other
    const steps = order.reduce<{ name: string; depth: number; kept: number; passes: boolean }[]>((steps, name) => {
        const kept = steps.at(-1)?.passes === false ? steps.at(-1)!.kept : (steps.at(-1)?.depth ?? Infinity);
        const depth = alone[name][i];
        return [...steps, { name, depth, kept, passes: depth !== Infinity && (!test || depth < kept) }];
    }, []);
    const move = (x: number, y: number) => setProbe({ x: Math.min(WIDTH - 1, Math.max(0, Math.floor(x))), y: Math.min(HEIGHT - 1, Math.max(0, Math.floor(y))) });
    const marker = { x: probe.x + 0.5, y: probe.y + 0.5 };

    return (
        <>
            <div className="grid grid-cols-2 border-t">
                <Screen width={WIDTH} height={HEIGHT} label="An orange car and a blue car" paint={(context) => paintPixels(context, both)}>
                    <svg viewBox={`0 0 ${WIDTH} ${HEIGHT}`} className="pointer-events-none absolute inset-0 size-full">
                        <g className="pointer-events-auto">
                            <Handle label="Pixel to look at" text={`Column ${probe.x}, row ${probe.y}`} value={i} min={0} max={WIDTH * HEIGHT - 1} at={marker} scale={0.45} color="#17181d" onDrag={({ x, y }) => move(x, y)} onStep={(direction) => move(probe.x + direction * 2, probe.y)} />
                        </g>
                    </svg>
                </Screen>
                <div className="relative border-l">
                    <Screen
                        width={WIDTH}
                        height={HEIGHT}
                        label="The depth buffer: white is close and black is far"
                        className={test ? undefined : 'opacity-25'}
                        paint={(context) => {
                            const color = new Uint8ClampedArray(both.color);
                            both.depth.forEach((depth, i) => {
                                const gray = grayOf(depth, CAMERA.distance - 2.6, CAMERA.distance + 4.6);
                                color.set([gray, gray, gray], i * 4);
                            });
                            paintPixels(context, { width: WIDTH, height: HEIGHT, color });
                        }}
                    >
                        <svg viewBox={`0 0 ${WIDTH} ${HEIGHT}`} className="absolute inset-0 size-full">
                            <circle cx={marker.x} cy={marker.y} r={4} fill="none" stroke="#17181d" strokeWidth={2.4} />
                            <circle cx={marker.x} cy={marker.y} r={4} fill="none" stroke="#ffffff" strokeWidth={1.2} />
                        </svg>
                    </Screen>
                </div>
                <p className="border-t px-5 py-2 text-xs text-muted-foreground">Picture</p>
                <p className="border-t border-l px-5 py-2 text-xs text-muted-foreground">{test ? 'Depth buffer: white is close, black is far' : 'Depth buffer: nobody looks at it'}</p>
            </div>
            <div className="flex flex-wrap items-center gap-x-6 gap-y-3 border-t px-5 py-3.5 text-sm">
                <div className="flex min-w-64 flex-1 items-center gap-4">
                    <span className="shrink-0">Blue car</span>
                    <Slider aria-label="How far behind the blue car is" min={-FAR} max={FAR} step={0.05} value={[meters]} onValueChange={([to]) => setMeters(to)} />
                    <span className="w-24 shrink-0 font-mono text-xs tabular-nums">
                        {Math.abs(meters).toFixed(1)} m {meters < 0 ? 'in front' : 'behind'}
                    </span>
                </div>
                <div className="flex flex-wrap gap-2">
                    <OnOff on={blueLast} onChange={setBlueLast}>
                        Blue is drawn last
                    </OnOff>
                    <OnOff on={test} onChange={setTest}>
                        Depth test
                    </OnOff>
                </div>
            </div>
            <ol className="grid gap-x-5 gap-y-3 border-t px-5 py-3.5 text-sm sm:grid-cols-2">
                {steps.map(({ name, depth, kept, passes }, step) => (
                    <li key={name} className="flex gap-3">
                        <span aria-hidden className="mt-1 size-3.5 shrink-0 rounded-sm" style={{ backgroundColor: name === 'orange' ? '#ff731f' : '#408cff' }} />
                        <span>
                            <span className="block font-medium">
                                {step + 1}. The {name} car
                            </span>
                            {depth === Infinity ? (
                                <span className="text-muted-foreground">It does not touch this pixel.</span>
                            ) : (
                                <>
                                    <span className="block font-mono text-[13px] tabular-nums">{test ? `${depth.toFixed(2)} < ${kept === Infinity ? '∞' : kept.toFixed(2)}? ${passes ? 'Yes' : 'No'}` : `${depth.toFixed(2)}`}</span>
                                    <span className="text-muted-foreground">{passes ? (test ? 'It keeps the pixel, and writes its distance.' : 'It paints over whatever was there.') : 'It is thrown away: something closer is already there.'}</span>
                                </>
                            )}
                        </span>
                    </li>
                ))}
            </ol>
        </>
    );
}
