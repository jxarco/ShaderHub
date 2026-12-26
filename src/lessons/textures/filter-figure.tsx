import { useMemo, useState } from 'react';
import { Choice } from '../book/choice';
import { Controls } from '../book/control';
import { Handle } from '../book/handle';
import { clamp, show } from '../book/plane';
import { Readout } from '../book/text';
import type { Vec3 } from '../car/raster';
import { css, Screen } from '../car/screen';
import { around, bilinear, carPicture, nearest, shadePixels } from './picture';

const [COLUMNS, ROWS] = [28, 21];
/** How much of the image the close view has. */
const CLOSE = 6;
const CELL = 320 / CLOSE;

/** Between the texels of an image: one of them, or a mix of four. */
export function FilterFigure() {
    const picture = useMemo(() => carPicture(COLUMNS, ROWS), []);
    const [mode, setMode] = useState<'nearest' | 'linear'>('linear');
    const [at, setAt] = useState({ x: 19.7, y: 9.2 });
    const [u, v] = [at.x / COLUMNS, at.y / ROWS];
    const four = around(picture, u, v);
    const read = mode === 'nearest' ? nearest : bilinear;
    const color: Vec3 = read(picture, u, v);
    // The close view stays still while the point is inside
    const corner = { x: clamp(Math.floor(at.x / 3) * 3 - 1, 0, COLUMNS - CLOSE), y: clamp(Math.floor(at.y / 3) * 3 - 1, 0, ROWS - CLOSE) };
    const move = (x: number, y: number) => setAt({ x: clamp(x, 0.6, COLUMNS - 0.6), y: clamp(y, 0.6, ROWS - 0.6) });
    const onClose = (x: number, y: number) => ({ x: (x - corner.x) * CELL, y: 320 - (y - corner.y) * CELL });
    const point = onClose(at.x, at.y);
    const own = { column: Math.floor(at.x), row: Math.floor(at.y) };

    return (
        <>
            <div className="grid border-t sm:grid-cols-[4fr_3fr]">
                <Screen width={336} height={252} label="The whole image, much bigger than it is" paint={(context) => shadePixels(context, (u, v) => read(picture, u, v))}>
                    <svg viewBox={`0 0 ${COLUMNS} ${ROWS}`} className="absolute inset-0 size-full">
                        <rect x={corner.x} y={ROWS - corner.y - CLOSE} width={CLOSE} height={CLOSE} fill="none" stroke="#ffffff" strokeWidth={0.15} />
                        <Handle label="Where to read" text={`Column ${show(at.x)}, row ${show(at.y)}`} value={at.x} min={0} max={COLUMNS} at={{ x: at.x, y: ROWS - at.y }} scale={0.055} color="var(--foreground)" onDrag={({ x, y }) => move(x, ROWS - y)} onNudge={(right, up) => move(at.x + right * 0.25, at.y + up * 0.25)} />
                    </svg>
                </Screen>
                <svg viewBox="0 0 320 320" className="block w-full max-sm:border-t sm:h-full sm:border-l" style={{ backgroundColor: '#0b0b0e' }}>
                    {Array.from({ length: CLOSE * CLOSE }, (_, i) => {
                        const [column, row] = [corner.x + (i % CLOSE), corner.y + Math.floor(i / CLOSE)];
                        const place = onClose(column, row + 1);
                        return <rect key={i} x={place.x + 1} y={place.y + 1} width={CELL - 2} height={CELL - 2} fill={css(picture.at(column, row))} />;
                    })}
                    {(mode === 'nearest' ? [{ ...own, weight: 1 }] : four).map(({ column, row, weight }) => {
                        const middle = onClose(column + 0.5, row + 0.5);
                        return (
                            <g key={`${column} ${row}`}>
                                <line x1={point.x} y1={point.y} x2={middle.x} y2={middle.y} stroke="#ffffff" strokeWidth={1 + weight * 8} strokeLinecap="round" opacity={0.8} />
                                <circle cx={middle.x} cy={middle.y} r={16} fill="#17181d" opacity={0.85} />
                                <text x={middle.x} y={middle.y} textAnchor="middle" dominantBaseline="central" className="font-mono text-[12px] select-none" fill="#ffffff">
                                    {show(weight, 2)}
                                </text>
                            </g>
                        );
                    })}
                    <circle cx={point.x} cy={point.y} r={9} fill={css(color)} stroke="#ffffff" strokeWidth={3} />
                </svg>
            </div>
            <Controls>
                <Choice
                    label="Filter"
                    options={[
                        { value: 'nearest', name: 'The nearest one' },
                        { value: 'linear', name: 'A mix of four' }
                    ]}
                    value={mode}
                    onChange={setMode}
                />
            </Controls>
            <Readout
                items={[
                    { label: 'Where it reads', value: `(${show(u, 3)}, ${show(v, 3)})`, note: `Column ${show(at.x)} and row ${show(at.y)}, in texels` },
                    {
                        label: 'What it gets',
                        value: (
                            <span className="flex items-center gap-2">
                                <span aria-hidden className="size-4 shrink-0 rounded-sm border" style={{ backgroundColor: css(color) }} />({color.map((value) => show(value, 2)).join(', ')})
                            </span>
                        )
                    },
                    { label: 'Texels that it reads', value: mode === 'nearest' ? 1 : 4, note: mode === 'nearest' ? 'The one where the point falls' : 'Their weights add up to 1' }
                ]}
            />
        </>
    );
}
