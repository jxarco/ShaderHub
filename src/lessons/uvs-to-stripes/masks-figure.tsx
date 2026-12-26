import { useState } from 'react';
import { Choice } from '../book/choice';
import { Control, Controls } from '../book/control';
import { OnOff } from '../book/on-off';
import { M, Readout } from '../book/text';
import { Screen } from '../car/screen';

const SIZE = 120;
const COLORS = [
    [255, 115, 31],
    [26, 41, 158]
];
const stripe = (x: number, count: number) => Number((x * count) % 1 >= 0.5);

const WAYS: { name: string; formula: string; value: (a: number, b: number) => number; text: string }[] = [
    { name: 'Multiply', formula: 'a \\times b', value: (a, b) => a * b, text: 'White only where both are. It is an “and”.' },
    { name: 'max', formula: '\\max(a,\\ b)', value: (a, b) => Math.max(a, b), text: 'White where at least one is. It is an “or”.' },
    { name: 'Take away', formula: 'a \\times (1 - b)', value: (a, b) => a * (1 - b), text: 'The first one, with holes in the shape of the second.' },
    { name: 'Difference', formula: '\\lvert a - b \\rvert', value: (a, b) => Math.abs(a - b), text: 'White where only one of them is. And there is your chessboard.' }
];

/** Two black and white pictures, and what comes out of calculating with them. */
export function MasksFigure() {
    const [chosen, setChosen] = useState(0);
    const [counts, setCounts] = useState([4, 4]);
    const [color, setColor] = useState(false);
    const { formula, value, text } = WAYS[chosen];
    const panels: { name: string; at: (x: number, y: number) => number; paint?: boolean }[] = [
        { name: 'a', at: (x) => stripe(x, counts[0]) },
        { name: 'b', at: (_, y) => stripe(y, counts[1]) },
        { name: formula, at: (x, y) => value(stripe(x, counts[0]), stripe(y, counts[1])), paint: color }
    ];
    return (
        <>
            <div className="grid grid-cols-3 gap-3 border-t p-5 sm:gap-4">
                {panels.map(({ name, at, paint }) => (
                    <div key={name} className="min-w-0 text-center">
                        <Screen
                            width={SIZE}
                            height={SIZE}
                            label={paint === undefined ? `The mask ${name}` : 'The result'}
                            className="overflow-hidden rounded-lg border"
                            paint={(context) => {
                                for (let x = 0; x < SIZE; x++) {
                                    for (let y = 0; y < SIZE; y++) {
                                        const t = at((x + 0.5) / SIZE, 1 - (y + 0.5) / SIZE);
                                        context.fillStyle = paint ? `rgb(${COLORS[Math.round(t)].join(' ')})` : `rgb(${t * 255} ${t * 255} ${t * 255})`;
                                        context.fillRect(x, y, 1, 1);
                                    }
                                }
                            }}
                        />
                        <p className="mt-2 text-sm">
                            <M>{name}</M>
                        </p>
                    </div>
                ))}
            </div>
            <Controls>
                <Choice label="How to join them" options={WAYS.map(({ name }, i) => ({ value: i, name }))} value={chosen} onChange={setChosen} />
                <OnOff on={color} onChange={setColor}>
                    Use it to mix two colors
                </OnOff>
                {counts.map((count, i) => (
                    <Control key={i} name={<>Times in <M>{'ab'[i]}</M></>} label={`Times in ${'ab'[i]}`} value={count} text={String(count)} min={1} max={10} step={1} onChange={(to) => setCounts(counts.map((old, j) => (j === i ? to : old)))} />
                ))}
            </Controls>
            <Readout items={[{ label: 'What it does', value: <span className="font-sans text-sm font-normal">{text}</span> }]} />
        </>
    );
}
