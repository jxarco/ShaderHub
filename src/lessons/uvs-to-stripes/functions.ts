import { clamp, show } from '../book/plane';
import type { CurveFunction } from './curve-figure';

const fract = (value: number) => value - Math.floor(value);
const call = (name: string, ...values: string[]) => `\\operatorname{${name}}(${values.join(',\\ ')})`;
const two = (value: number) => show(value, 2);

const COUNT = { name: 'Times', start: 6, min: 1, max: 12, step: 1 };

export const REPEAT: CurveFunction[] = [
    { name: 'As it is', formula: (x) => x, value: (x) => x, text: 'One slope from side to side, from black to white.' },
    { name: 'Multiply', formula: (x, [n]) => `${n}\\,${x}`, value: (x, [n]) => x * n, settings: [COUNT], text: 'Steeper. It gets to 1 sooner, and goes on up.' },
    { name: 'fract', formula: (x, [n]) => call('fract', `${n}\\,${x}`), value: (x, [n]) => fract(x * n), settings: [COUNT], text: 'Only the decimals, so at each whole number it starts again.' },
    { name: 'floor', formula: (x, [n]) => `${call('floor', `${n}\\,${x}`)} / ${n}`, value: (x, [n]) => Math.floor(x * n) / n, settings: [COUNT], text: 'The part that fract throws away: in which repetition you are.' }
];

const smoothstep = (from: number, to: number, x: number) => {
    const t = clamp((x - from) / (to - from || 1e-6), 0, 1);
    return t * t * (3 - 2 * t);
};

export const CUT: CurveFunction[] = [
    { name: 'step', formula: (x, [edge]) => call('step', two(edge), x), value: (x, [edge]) => (x >= edge ? 1 : 0), settings: [{ name: 'Edge', start: 0.5, min: 0, max: 1, step: 0.01 }], text: 'All or nothing: 0 before the edge, and 1 after it.' },
    {
        name: 'smoothstep',
        formula: (x, [from, to]) => call('smoothstep', two(from), two(to), x),
        value: (x, [from, to]) => smoothstep(from, to, x),
        settings: [
            { name: 'From', start: 0.35, min: 0, max: 1, step: 0.01 },
            { name: 'To', start: 0.65, min: 0, max: 1, step: 0.01 }
        ],
        text: 'The same, but it takes its time, and it starts and ends gently.'
    }
];

export const FOLD: CurveFunction[] = [
    { name: 'abs', formula: (x) => `\\lvert ${x} - 0.5 \\rvert \\times 2`, value: (x) => Math.abs(x - 0.5) * 2, text: 'It folds the paper in the middle, so both sides are the same.' },
    { name: '1 - x', formula: (x) => `1 - ${x}`, value: (x) => 1 - x, text: 'The negative of a photo: what was black is white.' },
    { name: 'pow', formula: (x, [n]) => call('pow', x, two(n)), value: (x, [n]) => x ** n, settings: [{ name: 'Power', start: 3, min: 0.2, max: 8, step: 0.1 }], text: 'It keeps 0 and 1 where they are, and bends what is in between.' },
    {
        name: 'clamp',
        formula: (x, [from, to]) => call('clamp', x, two(from), two(to)),
        value: (x, [from, to]) => Math.min(Math.max(x, from), to),
        settings: [
            { name: 'Low', start: 0.25, min: 0, max: 1, step: 0.01 },
            { name: 'High', start: 0.75, min: 0, max: 1, step: 0.01 }
        ],
        text: 'It does not let the value go out between two limits.'
    }
];
