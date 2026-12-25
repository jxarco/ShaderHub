import { useMemo, useState } from 'react';
import { Button } from '@/components/ui/button';
import { Arrow, Handle, Label, LIGHT } from '../book/handle';
import { M, Readout } from '../book/text';
import { carMesh } from '../car/car';
import { MIDDLE, render, toScreen } from '../car/raster';
import { paintPixels, Screen } from '../car/screen';

/** The side view, in meters from the eye. */
const EYE = { x: 34, y: 96 };
const METER = 54;
const RANGE = { min: 2, max: 8 };
/** The point to follow is on the roof, on the side of the camera. */
const ROOF = { height: 1.46 - MIDDLE, inside: 0.58 };
const FOCAL = 1.42;
const [WIDTH, HEIGHT] = [640, 400];

/** The car from its front: half of its outline, with its height and its width. */
const OUTLINE = [
    [0, 0.22],
    [0.78, 0.22],
    [0.88, 0.57],
    [0.81, 0.92],
    [0.58, 1.46]
];

const place = (z: number, y: number) => ({ x: EYE.x + z * METER, y: EYE.y - y * METER });

/** A point, its ray to the eye, and where it crosses the screen. */
export function ProjectionFigure() {
    const [distance, setDistance] = useState(4);
    const car = useMemo(() => carMesh(24), []);
    const center = distance + ROOF.inside;
    const buffers = useMemo(() => render(WIDTH, HEIGHT, car, { yaw: 0, pitch: 0, distance: center, focal: FOCAL }), [car, center]);
    const onScreen = ROOF.height / distance;
    const [point, crossing] = [place(distance, ROOF.height), place(1, onScreen)];
    const dot = toScreen([-0.45, ROOF.height, distance], FOCAL, WIDTH, HEIGHT);
    const move = (to: number) => setDistance(Math.min(RANGE.max, Math.max(RANGE.min, Math.round(to * 20) / 20)));
    const outline = [...OUTLINE.map(([z, y]) => place(center + z, y - MIDDLE)), ...OUTLINE.toReversed().map(([z, y]) => place(center - z, y - MIDDLE))];
    const ground = place(0, -MIDDLE).y;

    return (
        <>
            <svg viewBox="0 28 560 122" className="block w-full">
                <line x1={0} y1={ground} x2={560} y2={ground} stroke="var(--border)" strokeWidth={1.5} />
                <line x1={EYE.x} y1={EYE.y} x2={550} y2={EYE.y} stroke="var(--input)" strokeDasharray="3 5" />
                {[-0.74, 0.74].map((z) => (
                    <rect key={z} x={place(center + z, 0).x - 7} y={place(0, 0.68 - MIDDLE).y} width={14} height={0.68 * METER} rx={3} fill="var(--foreground)" />
                ))}
                <polygon points={outline.map(({ x, y }) => `${x},${y}`).join(' ')} fill="color-mix(in srgb, var(--light) 28%, var(--card))" stroke={LIGHT} strokeWidth={2} strokeLinejoin="round" />

                {/* The glass, as tall as what the camera sees */}
                <line x1={place(1, 0).x} y1={place(1, 1 / FOCAL).y} x2={place(1, 0).x} y2={place(1, -1 / FOCAL).y} stroke="var(--input)" strokeWidth={5} strokeLinecap="round" />
                <Label at={{ x: place(1, 0).x, y: place(1, 1 / FOCAL).y - 13 }}>
                    glass
                </Label>
                <line x1={EYE.x} y1={EYE.y} x2={point.x} y2={point.y} stroke="var(--foreground)" strokeWidth={1.5} />
                <Arrow from={{ x: crossing.x, y: EYE.y }} to={crossing} color="var(--view)" width={3} />
                <Label at={{ x: crossing.x + 15, y: (EYE.y + crossing.y) / 2 + 1 }} color="var(--view)">
                    y′
                </Label>
                <circle cx={crossing.x} cy={crossing.y} r={4.5} fill="var(--view)" stroke="var(--card)" strokeWidth={1.5} />
                <circle cx={point.x} cy={point.y} r={4.5} fill="var(--foreground)" stroke="var(--card)" strokeWidth={1.5} />
                <Label at={{ x: point.x, y: point.y - 15 }} color="var(--foreground)">
                    P
                </Label>
                <path d={`M${EYE.x - 24} ${EYE.y - 11} h16 v22 h-16 z M${EYE.x - 8} ${EYE.y} l9 -7 v14 z`} fill="var(--foreground)" strokeLinejoin="round" />
                <Label at={{ x: (place(1, 0).x + point.x) / 2, y: EYE.y + 14 }}>z</Label>
                <Handle label="Distance to the car" text={`${distance.toFixed(2)} meters`} value={distance} min={RANGE.min} max={RANGE.max} at={{ x: place(center, 0).x, y: EYE.y + 4 }} color={LIGHT} onDrag={({ x }) => move((x - EYE.x) / METER - ROOF.inside)} onStep={(direction) => move(distance + direction * 0.25)} />
            </svg>
            <div className="grid border-t sm:grid-cols-[3fr_2fr]">
                <Screen width={WIDTH} height={HEIGHT} label="What the camera sees: the car from its side" paint={(context) => paintPixels(context, buffers)}>
                    <svg viewBox={`0 0 ${WIDTH} ${HEIGHT}`} className="absolute inset-0 size-full">
                        <line x1={0} y1={HEIGHT / 2} x2={WIDTH} y2={HEIGHT / 2} stroke="#ffffff" strokeOpacity={0.35} strokeDasharray="5 7" />
                        <line x1={dot.x} y1={HEIGHT / 2} x2={dot.x} y2={dot.y} stroke="#7cc7e8" strokeWidth={5} />
                        <circle cx={dot.x} cy={dot.y} r={8} fill="#7cc7e8" stroke="#17181d" strokeWidth={3} />
                    </svg>
                </Screen>
                <div className="flex flex-col justify-center gap-4 px-5 py-5 max-sm:border-t sm:border-l">
                    <div className="text-lg">
                        <M>{`y' = \\dfrac{y}{z} = \\dfrac{${ROOF.height.toFixed(2)}}{${distance.toFixed(2)}} = ${onScreen.toFixed(2)}`}</M>
                    </div>
                    <div className="flex flex-wrap gap-2">
                        {[2, 4, 8].map((meters) => (
                            <Button key={meters} variant="outline" onClick={() => setDistance(meters)}>
                                {meters} m
                            </Button>
                        ))}
                    </div>
                </div>
            </div>
            <Readout
                items={[
                    { label: <><M>y</M>, height of P</>, value: `${ROOF.height.toFixed(2)} m`, note: 'It never changes' },
                    { label: <><M>z</M>, distance to P</>, value: `${distance.toFixed(2)} m` },
                    { label: <><M>{"y'"}</M>, height on the screen</>, value: onScreen.toFixed(2), note: `${Math.round(onScreen * FOCAL * 100)}% of the way to its top` }
                ]}
            />
        </>
    );
}
