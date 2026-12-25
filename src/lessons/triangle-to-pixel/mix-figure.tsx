import { useState } from 'react';
import { Button } from '@/components/ui/button';
import { Handle, Label, type Point } from '../book/handle';
import { M } from '../book/text';
import { isInside, weights, type Vec3 } from '../car/raster';
import { css, Screen } from '../car/screen';

const [WIDTH, HEIGHT] = [400, 300];
const CORNERS: Point[] = [
    { x: 200, y: 34 },
    { x: 356, y: 258 },
    { x: 44, y: 258 }
];
const COLORS: Vec3[] = [
    [1, 0.72, 0.1],
    [0.95, 0.15, 0.45],
    [0.1, 0.5, 1]
];
const NAMES = ['A', 'B', 'C'];
const PLACES: { label: string; weights: Vec3 }[] = [
    { label: 'On A', weights: [1, 0, 0] },
    { label: 'Between A and B', weights: [0.5, 0.5, 0] },
    { label: 'In the middle', weights: [1 / 3, 1 / 3, 1 / 3] }
];

const mix = (w: Vec3): Vec3 => [0, 1, 2].map((i) => COLORS[0][i] * w[0] + COLORS[1][i] * w[1] + COLORS[2][i] * w[2]) as Vec3;
const pointOf = (w: Vec3): Point => ({ x: CORNERS.reduce((sum, { x }, i) => sum + x * w[i], 0), y: CORNERS.reduce((sum, { y }, i) => sum + y * w[i], 0) });

/** The weights of the closest point inside, or almost: without the negative ones, the rest still have to add up to 1. */
function inside(point: Point): Vec3 {
    const w = weights(CORNERS[0], CORNERS[1], CORNERS[2], point).map((weight) => Math.max(0, weight));
    const total = w[0] + w[1] + w[2];
    return [w[0] / total, w[1] / total, w[2] / total];
}

/** It never changes, so it is painted only once for each canvas. */
const painted = new WeakSet<HTMLCanvasElement>();
function paint(context: CanvasRenderingContext2D) {
    if (painted.has(context.canvas)) return;
    painted.add(context.canvas);
    const image = context.createImageData(WIDTH * 2, HEIGHT * 2);
    for (let i = 0; i < WIDTH * HEIGHT * 4; i++) {
        const w = weights(CORNERS[0], CORNERS[1], CORNERS[2], { x: ((i % (WIDTH * 2)) + 0.5) / 2, y: (Math.floor(i / (WIDTH * 2)) + 0.5) / 2 });
        if (isInside(w)) image.data.set([...mix(w).map((value) => value * 255), 255], i * 4);
    }
    context.putImageData(image, 0, 0);
}

/** One color in each vertex, and what a point in between gets from each one. */
export function MixFigure() {
    const [w, setWeights] = useState<Vec3>([0.55, 0.3, 0.15]);
    const point = pointOf(w);
    const color = mix(w);
    const step = (direction: number) => {
        // Around the middle, without getting out
        const angle = direction * 0.15;
        const middle = pointOf([1 / 3, 1 / 3, 1 / 3]);
        const [x, y] = [point.x - middle.x, point.y - middle.y];
        setWeights(inside({ x: middle.x + x * Math.cos(angle) - y * Math.sin(angle), y: middle.y + x * Math.sin(angle) + y * Math.cos(angle) }));
    };
    return (
        <div className="grid border-t sm:grid-cols-[3fr_2fr]">
            <Screen width={WIDTH * 2} height={HEIGHT * 2} label="A triangle with a different color in each corner, mixed in between" paint={paint}>
                <svg viewBox={`0 0 ${WIDTH} ${HEIGHT}`} className="absolute inset-0 size-full">
                    {CORNERS.map((corner, i) => (
                        <g key={i}>
                            <line x1={corner.x} y1={corner.y} x2={point.x} y2={point.y} stroke="#ffffff" strokeWidth={1 + w[i] * 9} strokeLinecap="round" opacity={0.85} />
                            <Label at={{ x: corner.x + [0, 20, -20][i], y: corner.y + [-16, 14, 14][i] }} color="#ffffff">
                                {NAMES[i]}
                            </Label>
                        </g>
                    ))}
                    <Handle label="Point of the triangle" text={w.map((weight, i) => `${Math.round(weight * 100)}% of ${NAMES[i]}`).join(', ')} value={w[0] * 100} min={0} max={100} at={point} color="#17181d" onDrag={(to) => setWeights(inside(to))} onStep={step} />
                </svg>
            </Screen>
            <div className="flex flex-col justify-center gap-4 px-5 py-5 max-sm:border-t sm:border-l">
                <dl className="grid gap-3">
                    {NAMES.map((name, i) => (
                        <div key={name}>
                            <dt className="mb-1 flex justify-between text-sm">
                                <span>
                                    <M>{`w_${name}`}</M>
                                </span>
                                <span className="font-mono font-medium tabular-nums">{w[i].toFixed(2)}</span>
                            </dt>
                            <dd className="h-2.5 overflow-hidden rounded-full bg-secondary">
                                <div className="h-full rounded-full" style={{ width: `${w[i] * 100}%`, backgroundColor: css(COLORS[i]) }} />
                            </dd>
                        </div>
                    ))}
                </dl>
                <div className="flex items-center gap-3">
                    <span className="size-11 shrink-0 rounded-lg border" style={{ backgroundColor: css(color) }} />
                    <span>
                        <span className="block text-xs text-muted-foreground">What this pixel gets</span>
                        <span className="font-mono text-sm font-medium tabular-nums">{color.map((value) => value.toFixed(2)).join(', ')}</span>
                    </span>
                </div>
                <div className="flex flex-wrap gap-2">
                    {PLACES.map(({ label, weights }) => (
                        <Button key={label} variant="outline" onClick={() => setWeights(weights)}>
                            {label}
                        </Button>
                    ))}
                </div>
            </div>
        </div>
    );
}
