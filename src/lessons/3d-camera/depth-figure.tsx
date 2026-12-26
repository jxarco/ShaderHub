import { useMemo, useState } from 'react';
import { PlayButton, useClock } from '../book/clock';
import { Control, Controls } from '../book/control';
import { A, B, Label } from '../book/handle';
import { show } from '../book/plane';
import { Readout } from '../book/text';
import type { Mesh, Vec3 } from '../car/raster';
import { paintPixels, Screen } from '../car/screen';
import { lookAt } from '../space/matrix';
import { drawStage } from '../space/stage';

const [WIDTH, HEIGHT] = [400, 185];
const FAR = 200;
/** What fits in a depth buffer of 16 bits. */
const VALUES = 2 ** 16 - 1;
const LINE_HEIGHT = 0.02;

/** Flat rectangles on the floor, from left to right and from close to far. */
function strips(items: { left: number; right: number; from: number; to: number; height: number; color: Vec3 }[]): Mesh {
    return {
        vertices: items.flatMap(({ left, right, from, to, height }): Vec3[] => [[left, height, -from], [right, height, -from], [right, height, -to], [left, height, -to]]),
        triangles: items.flatMap((_, i): Mesh['triangles'] => [[i * 4, i * 4 + 1, i * 4 + 2], [i * 4, i * 4 + 2, i * 4 + 3]]),
        colors: items.flatMap(({ color }) => [color, color])
    };
}

const PLOT = { left: 46, right: 24, top: 18, bottom: 34, width: 640, height: 190 };
/** How many meters the plot shows. */
const SHOWN = 50;
const across = (distance: number) => PLOT.left + (distance / SHOWN) * (PLOT.width - PLOT.left - PLOT.right);
const up = (depth: number) => PLOT.height - PLOT.bottom - depth * (PLOT.height - PLOT.top - PLOT.bottom);

/** Two surfaces almost at the same place, and how many numbers there are to tell them apart. */
export function DepthFigure() {
    const clock = useClock();
    // The slider goes by powers of 10
    const [power, setPower] = useState(-2);
    const near = 10 ** power;
    const [road, lines] = useMemo(
        () => [
            strips([
                { left: -60, right: 60, from: -5, to: 190, height: -0.05, color: [0.36, 0.5, 0.33] },
                { left: -4, right: 4, from: -5, to: 190, height: 0, color: [0.24, 0.25, 0.29] }
            ]),
            strips([
                ...[-3.6, 3.4].map((left) => ({ left, right: left + 0.2, from: -5, to: 190, height: LINE_HEIGHT, color: [0.95, 0.95, 0.95] as Vec3 })),
                ...Array.from({ length: 33 }, (_, i) => ({ left: -0.12, right: 0.12, from: i * 6 - 6, to: i * 6 - 3, height: LINE_HEIGHT, color: [0.98, 0.78, 0.25] as Vec3 }))
            ])
        ],
        []
    );
    const depthOf = (distance: number) => (FAR / (FAR - near)) * (1 - near / distance);
    const keep = (distance: number) => Math.round(depthOf(distance) * VALUES);
    const walked = (clock.time * 1.5) % 6;
    const buffers = drawStage(WIDTH, HEIGHT, [{ mesh: road }, { mesh: lines }], lookAt([0.9, 1.5, -walked], [0.3, 0.6, -walked - 12]), 1.7, { near: Math.max(near, 0.02), keep });
    /** Where half of the numbers have been spent. */
    const half = (2 * near * FAR) / (FAR + near);
    /** How far two things have to be at 30 meters to get different numbers. */
    const step = (30 * 30) / (near * VALUES);
    const curve = Array.from({ length: 300 }, (_, i) => near + ((SHOWN - near) * (i / 299) ** 3)).map((distance) => `${across(distance).toFixed(1)},${up(depthOf(distance)).toFixed(1)}`);
    const text = (meters: number) => (meters < 1 ? `${show(meters * 100, meters < 0.1 ? 1 : 0)} cm` : `${show(meters)} m`);

    return (
        <>
            <div ref={clock.watch}>
                <Screen width={WIDTH} height={HEIGHT} label="A road, with lines painted 2 centimeters over it" paint={(context) => paintPixels(context, buffers)} className="border-t" />
            </div>
            <svg viewBox={`0 0 ${PLOT.width} ${PLOT.height}`} className="block w-full border-t">
                {[0, 0.5, 1].map((depth) => (
                    <g key={depth}>
                        <line x1={PLOT.left} x2={PLOT.width - PLOT.right} y1={up(depth)} y2={up(depth)} stroke="var(--border)" />
                        <Label at={{ x: PLOT.left - 10, y: up(depth) }} anchor="end">
                            {String(depth)}
                        </Label>
                    </g>
                ))}
                {[0, 10, 20, 30, 40, 50].map((distance) => (
                    <Label key={distance} at={{ x: across(distance), y: PLOT.height - 16 }}>
                        {distance === 50 ? '50 m' : String(distance)}
                    </Label>
                ))}
                <line x1={across(half)} x2={across(half)} y1={up(0)} y2={up(0.5)} stroke={B} strokeWidth={2} strokeDasharray="3 4" />
                <polyline points={curve.join(' ')} fill="none" stroke={A} strokeWidth={3} strokeLinejoin="round" />
                <circle cx={across(half)} cy={up(0.5)} r={5} fill={B} stroke="var(--card)" strokeWidth={2} />
            </svg>
            <Controls>
                <Control name="Near plane" label="Near plane" value={power} text={text(near)} min={-2} max={0.5} step={0.05} onChange={setPower} />
                <PlayButton clock={clock} />
            </Controls>
            <Readout
                items={[
                    { label: 'Half of the numbers are for', value: <span style={{ color: B }}>{`the first ${text(half)}`}</span>, note: `Of the ${FAR} m that it can see` },
                    { label: 'What it can tell apart at 30 m', value: text(step), note: 'Anything closer together gets the same number' },
                    { label: 'From the road to the lines', value: text(LINE_HEIGHT), note: 'As with a real sticker' }
                ]}
            />
        </>
    );
}
