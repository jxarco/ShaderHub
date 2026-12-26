import { useState } from 'react';
import { Choice } from '../book/choice';
import { useBook } from '../book/context';
import { Controls } from '../book/control';
import { Handle } from '../book/handle';
import { clamp, show } from '../book/plane';
import { Readout } from '../book/text';
import { Screen } from '../car/screen';

const SIZES = [
    { columns: 16, rows: 10 },
    { columns: 64, rows: 40 },
    { columns: 320, rows: 200 }
];

type Color = [number, number, number];

/** What the function returns, as it is written and as it is calculated. */
const PROGRAMS: { name: string; code: string; color: (x: number, y: number) => Color; text: string }[] = [
    { name: 'One color', code: 'vec4(1.0, 0.45, 0.12, 1.0)', color: () => [1, 0.45, 0.12], text: 'It ignores where it is, so all of them answer the same' },
    { name: 'By column', code: 'vec4(fragUV.x, 0.0, 0.0, 1.0)', color: (x) => [x, 0, 0], text: 'More red the further to the right' },
    { name: 'By row', code: 'vec4(0.0, fragUV.y, 0.0, 1.0)', color: (_, y) => [0, y, 0], text: 'More green the higher up' },
    { name: 'Both', code: 'vec4(fragUV.x, fragUV.y, 0.0, 1.0)', color: (x, y) => [x, y, 0], text: 'Red from the column, and green from the row' }
];

const css = (color: Color) => `rgb(${color.map((value) => Math.round(value * 255)).join(' ')})`;

/** The same program for every pixel, and what it does in one of them. */
export function FunctionFigure() {
    const { language } = useBook();
    const [chosen, setChosen] = useState(3);
    const [size, setSize] = useState(0);
    const [at, setAt] = useState({ x: 0.7, y: 0.75 });
    const { columns, rows } = SIZES[size];
    const program = PROGRAMS[chosen];
    const code = language === 'wgsl' ? program.code.replace('vec4', 'vec4f') : program.code;

    const [column, row] = [Math.min(columns - 1, Math.floor(at.x * columns)), Math.min(rows - 1, Math.floor(at.y * rows))];
    // Each pixel asks from its center
    const [x, y] = [(column + 0.5) / columns, (row + 0.5) / rows];
    const color = program.color(x, y);
    const move = (toX: number, toY: number) => setAt({ x: clamp(toX, 0.001, 0.999), y: clamp(toY, 0.001, 0.999) });

    return (
        <>
            <Screen
                width={columns}
                height={rows}
                label={`A picture of ${columns} by ${rows} pixels`}
                paint={(context) => {
                    for (let i = 0; i < columns; i++) {
                        for (let j = 0; j < rows; j++) {
                            context.fillStyle = css(program.color((i + 0.5) / columns, (j + 0.5) / rows));
                            context.fillRect(i, rows - 1 - j, 1, 1);
                        }
                    }
                }}
            >
                <svg viewBox="0 0 640 400" className="absolute inset-0 size-full">
                    <rect x={(column / columns) * 640} y={((rows - 1 - row) / rows) * 400} width={640 / columns} height={400 / rows} fill="none" stroke="#ffffff" strokeWidth={2.5} />
                    <Handle
                        label="Pixel to follow"
                        text={`Column ${column}, row ${row}`}
                        value={column}
                        min={0}
                        max={columns - 1}
                        at={{ x: x * 640, y: (1 - y) * 400 }}
                        color="var(--foreground)"
                        onDrag={(to) => move(to.x / 640, 1 - to.y / 400)}
                        onNudge={(right, up) => move(x + right / columns, y + up / rows)}
                    />
                </svg>
            </Screen>
            <Controls>
                <Choice label="Program" options={PROGRAMS.map(({ name }, i) => ({ value: i, name }))} value={chosen} onChange={setChosen} />
                <Choice label="Pixels" options={SIZES.map(({ columns, rows }, i) => ({ value: i, name: `${columns} × ${rows}` }))} value={size} onChange={setSize} />
            </Controls>
            <Readout
                items={[
                    { label: 'Goes in', value: `(${show(x, 2)}, ${show(y, 2)})`, note: 'Its fragUV' },
                    { label: 'What the function returns', value: <span className="text-sm">{code}</span>, note: program.text },
                    {
                        label: 'Comes out',
                        value: (
                            <span className="flex items-center gap-2">
                                <span aria-hidden className="size-4 shrink-0 rounded-sm border" style={{ backgroundColor: css(color) }} />({color.map((value) => show(value, 2)).join(', ')})
                            </span>
                        ),
                        note: `One of ${(columns * rows).toLocaleString('en')} answers`
                    }
                ]}
            />
        </>
    );
}
