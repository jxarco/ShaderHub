import { useMemo, useState } from 'react';
import { Slider } from '@/components/ui/slider';
import { Handle } from '../book/handle';
import { OnOff } from '../book/on-off';
import { Readout } from '../book/text';
import { carMesh } from '../car/car';
import { render } from '../car/raster';
import { paintPixels, Screen, VIEW } from '../car/screen';

const [WIDTH, HEIGHT] = [96, 60];
/** How many pixels the magnifier shows. */
const [COLUMNS, ROWS] = [7, 5];
const CHANNELS = ['Red', 'Green', 'Blue'];
const clamp = (value: number, min: number, max: number) => Math.min(max, Math.max(min, value));

/** A picture, and what is inside of one of its pixels. */
export function PixelFigure() {
    const base = useMemo(() => render(WIDTH, HEIGHT, carMesh(), VIEW), []);
    const [edits, setEdits] = useState<Record<number, number[]>>({});
    const [selected, setSelected] = useState({ x: 65, y: 28 });
    const [lights, setLights] = useState(false);

    const colorAt = (x: number, y: number) => edits[y * WIDTH + x] ?? [...base.color.subarray((y * WIDTH + x) * 4, (y * WIDTH + x) * 4 + 3)];
    const color = colorAt(selected.x, selected.y);
    // Around the pixel, without leaving the picture
    const corner = { x: clamp(selected.x - 3, 0, WIDTH - COLUMNS), y: clamp(selected.y - 2, 0, HEIGHT - ROWS) };
    const select = (x: number, y: number) => setSelected({ x: clamp(Math.round(x), 0, WIDTH - 1), y: clamp(Math.round(y), 0, HEIGHT - 1) });
    const step = (direction: number) => {
        const next = clamp(selected.y * WIDTH + selected.x + direction, 0, WIDTH * HEIGHT - 1);
        setSelected({ x: next % WIDTH, y: Math.floor(next / WIDTH) });
    };
    const handle = { x: corner.x + COLUMNS, y: corner.y + ROWS };

    return (
        <>
            <div className="grid sm:grid-cols-2">
                <Screen
                    width={WIDTH}
                    height={HEIGHT}
                    label="The car in a picture of 96 by 60 pixels"
                    paint={(context) => {
                        const pixels = new Uint8ClampedArray(base.color);
                        for (const [i, edited] of Object.entries(edits)) pixels.set(edited, Number(i) * 4);
                        paintPixels(context, { width: WIDTH, height: HEIGHT, color: pixels });
                    }}
                >
                    <svg viewBox={`0 0 ${WIDTH} ${HEIGHT}`} className="pointer-events-none absolute inset-0 size-full overflow-visible">
                        <rect x={corner.x} y={corner.y} width={COLUMNS} height={ROWS} fill="none" stroke="#ffffff" strokeWidth={0.5} />
                        <g className="pointer-events-auto">
                            <Handle
                                label="Pixel under the magnifier"
                                text={`Column ${selected.x}, row ${selected.y}`}
                                value={selected.y * WIDTH + selected.x}
                                min={0}
                                max={WIDTH * HEIGHT - 1}
                                at={handle}
                                scale={0.26}
                                color="var(--foreground)"
                                onDrag={({ x, y }) => select(x - 4, y - 3)}
                                onStep={step}
                            />
                        </g>
                    </svg>
                </Screen>
                <svg viewBox="0 0 8 5" className="block w-full max-sm:border-t sm:border-l" style={{ backgroundColor: '#0b0b0e' }}>
                    {Array.from({ length: COLUMNS * ROWS }, (_, i) => {
                        const at = { x: corner.x + (i % COLUMNS), y: corner.y + Math.floor(i / COLUMNS) };
                        const [r, g, b] = colorAt(at.x, at.y);
                        const [left, top] = [0.5 + (i % COLUMNS), Math.floor(i / COLUMNS)];
                        const isSelected = at.x === selected.x && at.y === selected.y;
                        return (
                            <g key={i} className="cursor-pointer" onClick={() => setSelected(at)}>
                                {lights ? (
                                    [`rgb(${r} 0 0)`, `rgb(0 ${g} 0)`, `rgb(0 0 ${b})`].map((fill, j) => <rect key={j} x={left + 0.05 + j * 0.31} y={top + 0.06} width={0.27} height={0.88} rx={0.05} fill={fill} />)
                                ) : (
                                    <rect x={left + 0.02} y={top + 0.02} width={0.96} height={0.96} fill={`rgb(${r} ${g} ${b})`} />
                                )}
                                {isSelected && <rect x={left} y={top} width={1} height={1} fill="none" stroke="#ffffff" strokeWidth={0.07} />}
                            </g>
                        );
                    })}
                </svg>
            </div>
            <div className="grid items-center gap-x-8 gap-y-4 border-t px-5 py-4 text-sm sm:grid-cols-[1fr_auto]">
                <div className="grid gap-3.5">
                    {CHANNELS.map((channel, i) => (
                        <div key={channel} className="flex items-center gap-4">
                            <span className="w-11 shrink-0">{channel}</span>
                            <Slider
                                aria-label={channel}
                                min={0}
                                max={255}
                                step={1}
                                value={[color[i]]}
                                onValueChange={([to]) => setEdits({ ...edits, [selected.y * WIDTH + selected.x]: color.map((value, j) => (j === i ? to : value)) })}
                            />
                        </div>
                    ))}
                </div>
                <div>
                    <OnOff on={lights} onChange={setLights}>
                        Show its three lights
                    </OnOff>
                </div>
            </div>
            <Readout
                items={[
                    { label: 'Pixel', value: `(${selected.x}, ${selected.y})`, note: 'Column and row' },
                    { label: 'As it is stored', value: color.join(', '), note: 'From 0 to 255' },
                    { label: 'As a shader sees it', value: color.map((value) => (value / 255).toFixed(2)).join(', '), note: 'From 0 to 1' }
                ]}
            />
        </>
    );
}
