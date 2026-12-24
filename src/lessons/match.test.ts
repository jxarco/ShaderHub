import { describe, expect, it } from 'vitest';
import { matchScore } from './match';

const pixels = (...colors: [number, number, number][]) => colors.flatMap((color) => [...color, 255]);
const black: [number, number, number] = [0, 0, 0];

describe('matchScore', () => {
    const start = pixels([100, 50, 10], black);
    const target = pixels([200, 150, 110], black);

    it('goes from 0 at the start to 1 at the target', () => {
        expect(matchScore(start, target, start)).toBe(0);
        expect(matchScore(start, target, target)).toBe(1);
        expect(matchScore(start, target, pixels([150, 100, 60], black))).toBeCloseTo(0.5);
    });

    it('does not count the background', () => {
        const wide = (color: [number, number, number]) => pixels(color, ...Array.from({ length: 50 }, () => black));
        expect(matchScore(wide([100, 50, 10]), wide([200, 150, 110]), wide([150, 100, 60]))).toBeCloseTo(0.5);
    });

    it('is 0 for something further than the start, and when there is nothing to compare', () => {
        expect(matchScore(start, target, pixels(black, black))).toBe(0);
        expect(matchScore(pixels(black), pixels(black), pixels(black))).toBe(0);
    });
});
