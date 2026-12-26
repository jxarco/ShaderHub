import { useState } from 'react';
import { Choice } from '../book/choice';
import { PlayButton, useClock } from '../book/clock';
import { Controls } from '../book/control';
import { show } from '../book/plane';
import { Readout } from '../book/text';

const [COLUMNS, ROWS] = [8, 5];
const [WIDTH, HEIGHT] = [480, 270];
const CELL = { width: WIDTH / COLUMNS, height: HEIGHT / ROWS };
const fract = (value: number) => value - Math.floor(value);

const VALUES: { name: string; value: (x: number, time: number) => number; different: number; text: string }[] = [
    { name: 'fragUV.x', value: (x) => x, different: COLUMNS, text: 'Each pixel has its own, and it never changes' },
    { name: 'iTime', value: (_, time) => time, different: 1, text: 'Everyone has the same one, and it changes in each frame' },
    { name: 'fragUV.x + iTime', value: (x, time) => x + time, different: COLUMNS, text: 'Different for each pixel, and also in each frame. It moves' }
];

/** The same expression in every pixel, as numbers. */
export function UniformFigure() {
    const clock = useClock();
    const [chosen, setChosen] = useState(1);
    const { value, different, text } = VALUES[chosen];
    const time = clock.time * 0.4;

    return (
        <>
            <svg ref={clock.watch} viewBox={`0 0 ${WIDTH} ${HEIGHT}`} className="block w-full border-t">
                {Array.from({ length: COLUMNS * ROWS }, (_, i) => {
                    const [column, row] = [i % COLUMNS, Math.floor(i / COLUMNS)];
                    const number = value((column + 0.5) / COLUMNS, time);
                    const gray = fract(number);
                    return (
                        <g key={i}>
                            <rect x={column * CELL.width} y={row * CELL.height} width={CELL.width + 0.5} height={CELL.height + 0.5} shapeRendering="crispEdges" fill={`rgb(${Math.round(gray * 255)} ${Math.round(gray * 255)} ${Math.round(gray * 255)})`} />
                            <text x={(column + 0.5) * CELL.width} y={(row + 0.5) * CELL.height} textAnchor="middle" dominantBaseline="central" className="pointer-events-none font-mono text-[14px] font-medium tabular-nums select-none" fill={gray > 0.5 ? '#000000' : '#ffffff'}>
                                {show(number, 2)}
                            </text>
                        </g>
                    );
                })}
            </svg>
            <Controls>
                <Choice label="Expression" options={VALUES.map(({ name }, i) => ({ value: i, name: <span className="font-mono text-[13px]">{name}</span> }))} value={chosen} onChange={setChosen} />
                <PlayButton clock={clock} />
            </Controls>
            <Readout
                items={[
                    { label: 'Different numbers in one frame', value: different, note: `In a picture of ${COLUMNS} by ${ROWS} pixels` },
                    { label: 'What it means', value: <span className="font-sans text-sm font-normal">{text}</span> }
                ]}
            />
        </>
    );
}
