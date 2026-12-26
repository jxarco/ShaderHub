import { describe, expect, it } from 'vitest';
import type { Vec3 } from '../car/raster';
import { around, bilinear, mipmaps, nearest, type Picture } from './picture';

const gray = (value: number): Vec3 => [value, value, value];
/** Four columns: 0, 1, 2 and 3 thirds. */
const slope: Picture = { width: 4, height: 4, at: (column) => gray(column / 3) };

describe('reading an image', () => {
    it('takes the texel where the point falls', () => {
        expect(nearest(slope, 0.49, 0.5)).toEqual(gray(1 / 3));
        expect(nearest(slope, 0.51, 0.5)).toEqual(gray(2 / 3));
    });

    it('mixes the four around it, with weights that add up to 1', () => {
        const weights = around(slope, 0.37, 0.81).map(({ weight }) => weight);
        expect(weights.reduce((sum, weight) => sum + weight, 0)).toBeCloseTo(1);
        expect(bilinear(slope, 0.5, 0.5)[0]).toBeCloseTo(0.5);
        // In the center of a texel, only that one counts
        expect(bilinear(slope, 0.375, 0.5)[0]).toBeCloseTo(1 / 3);
    });

    it('knows what to do out of the image', () => {
        expect(nearest(slope, 1.1, 0.5, 'clamp')).toEqual(gray(1));
        expect(nearest(slope, 1.1, 0.5, 'repeat')).toEqual(gray(0));
        expect(nearest(slope, 1.1, 0.5, 'mirror')).toEqual(gray(1));
        expect(nearest(slope, -0.3, 0.5, 'mirror')).toEqual(gray(1 / 3));
        expect(nearest(slope, -0.1, 0.5, 'repeat')).toEqual(gray(1));
    });
});

it('has smaller and smaller versions with the same average', () => {
    const levels = mipmaps(slope);
    expect(levels.map(({ width }) => width)).toEqual([4, 2, 1]);
    expect(levels[2].at(0, 0)[0]).toBeCloseTo(0.5);
});
