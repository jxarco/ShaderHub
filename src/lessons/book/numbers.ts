import type { Edit } from '@/format/declarations';

/** The numbers that a line of code gives to a name, such as the three of "let light = vec3f(0.6, 0.8, 0.5);". */
function numbersOf(code: string, name: string) {
    const line = new RegExp(`\\b${name}\\s*(?::[^=;\\n]+)?=(?!=)([^;\\n]*)`).exec(code);
    if (!line) return [];
    const from = line.index + line[0].length - line[1].length;
    // The 3 of vec3 is not one of them
    return [...line[1].matchAll(/(?<![\w.])-?(?:\d+\.?\d*|\.\d+)/g)].map((match) => ({ from: from + match.index, to: from + match.index + match[0].length, value: Number(match[0]) }));
}

export const readNumber = (code: string, name: string, i: number): number | null => numbersOf(code, name)[i]?.value ?? null;

export function writeNumber(code: string, name: string, i: number, value: number, step: number): Edit | null {
    const number = numbersOf(code, name)[i];
    if (!number) return null;
    // Shaders tell 1 from 1.0
    const decimals = Math.max(1, Math.ceil(-Math.log10(step) - 1e-9));
    return { from: number.from, to: number.to, insert: value.toFixed(decimals).replace(/^-(0\.0+)$/, '$1') };
}
