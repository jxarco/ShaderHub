import { useMemo, useState } from 'react';
import { Slider } from '@/components/ui/slider';
import { Handle, Label, type Point } from '../book/handle';
import { OnOff } from '../book/on-off';
import { Readout } from '../book/text';
import { isInside, weights } from '../car/raster';

const [WIDTH, HEIGHT] = [480, 300];
const NAMES = ['A', 'B', 'C'];
/** Four places of a pixel that are in different rows and columns, so a line at any angle crosses them one by one. */
const SAMPLES = [
    [0.375, 0.125],
    [0.875, 0.375],
    [0.125, 0.625],
    [0.625, 0.875]
];
const CENTER = [[0.5, 0.5]];

/** A triangle over the pixels, and the ones that it gets. */
export function RasterFigure() {
    const [corners, setCorners] = useState<Point[]>([
        { x: 92, y: 236 },
        { x: 214, y: 46 },
        { x: 408, y: 192 }
    ]);
    const [columns, setColumns] = useState(16);
    const [smooth, setSmooth] = useState(false);
    const size = WIDTH / columns;
    const rows = Math.ceil(HEIGHT / size);
    const samples = smooth ? SAMPLES : CENTER;

    /** A path with the pixels that have 1, 2, 3 or 4 of their samples inside. */
    const { paths, count, partial } = useMemo(() => {
        const paths = samples.map(() => '');
        let [count, partial] = [0, 0];
        const [a, b, c] = corners;
        for (let row = 0; row < rows; row++) {
            for (let column = 0; column < columns; column++) {
                const inside = samples.filter(([x, y]) => isInside(weights(a, b, c, { x: (column + x) * size, y: (row + y) * size }))).length;
                if (!inside) continue;
                count++;
                if (inside < samples.length) partial++;
                paths[inside - 1] += `M${column * size} ${row * size}h${size}v${size}h${-size}z`;
            }
        }
        return { paths, count, partial };
    }, [corners, columns, rows, size, samples]);

    const grid = Array.from({ length: columns + 1 }, (_, i) => `M${i * size} 0V${HEIGHT}`).join('') + Array.from({ length: rows + 1 }, (_, i) => `M0 ${i * size}H${WIDTH}`).join('');
    const move = (i: number, to: Point) => setCorners(corners.map((corner, j) => (j === i ? { x: Math.min(WIDTH - 12, Math.max(12, to.x)), y: Math.min(HEIGHT - 12, Math.max(12, to.y)) } : corner)));
    const middle = { x: (corners[0].x + corners[1].x + corners[2].x) / 3, y: (corners[0].y + corners[1].y + corners[2].y) / 3 };

    return (
        <>
            <svg viewBox={`0 0 ${WIDTH} ${HEIGHT}`} className="block w-full border-t">
                {paths.map((path, i) => (
                    <path key={i} d={path} fill="var(--view)" opacity={(0.62 * (i + 1)) / samples.length} />
                ))}
                <path d={grid} stroke="var(--input)" strokeWidth={columns > 40 ? 0.5 : 1} fill="none" />
                {columns <= 32 &&
                    Array.from({ length: columns * rows }, (_, i) =>
                        samples.map(([x, y], j) => <circle key={`${i}-${j}`} cx={((i % columns) + x) * size} cy={(Math.floor(i / columns) + y) * size} r={smooth ? 1.2 : 1.6} fill="var(--foreground)" opacity={0.55} />)
                    )}
                <polygon points={corners.map(({ x, y }) => `${x},${y}`).join(' ')} fill="none" stroke="var(--foreground)" strokeWidth={2} strokeLinejoin="round" />
                {corners.map((corner, i) => {
                    const away = Math.hypot(corner.x - middle.x, corner.y - middle.y) || 1;
                    return (
                        <g key={i}>
                            <Label at={{ x: corner.x + ((corner.x - middle.x) / away) * 22, y: corner.y + ((corner.y - middle.y) / away) * 22 }} color="var(--foreground)">
                                {NAMES[i]}
                            </Label>
                            <Handle label={`Vertex ${NAMES[i]}`} text={`${Math.round(corner.x)}, ${Math.round(corner.y)}`} value={corner.x} min={0} max={WIDTH} at={corner} color="var(--foreground)" onDrag={(to) => move(i, to)} onStep={(direction) => move(i, { x: corner.x + direction * 8, y: corner.y })} />
                        </g>
                    );
                })}
            </svg>
            <div className="flex flex-wrap items-center gap-x-6 gap-y-3 border-t px-5 py-3.5 text-sm">
                <div className="flex min-w-60 flex-1 items-center gap-4">
                    <span className="shrink-0">Resolution</span>
                    <Slider aria-label="Resolution" min={8} max={96} step={8} value={[columns]} onValueChange={([to]) => setColumns(to)} />
                </div>
                <OnOff on={smooth} onChange={setSmooth}>
                    4 samples per pixel
                </OnOff>
            </div>
            <Readout
                items={[
                    { label: 'Screen', value: `${columns} × ${rows}`, note: `${(columns * rows).toLocaleString('en')} pixels` },
                    { label: 'Fragments', value: count.toLocaleString('en'), note: 'Pixels with a sample inside' },
                    { label: 'Partly covered', value: smooth ? partial.toLocaleString('en') : '-', note: smooth ? 'They get a mix with what is behind' : 'With one sample it is all or nothing' }
                ]}
            />
        </>
    );
}
