import { describe, expect, it } from 'vitest';
import { cross2, dot2, lengthOf, minus, pair, place, read, towards, type Plane } from './plane';

const PLANE: Plane = { width: 400, height: 300, unit: 40, origin: { x: 100, y: 200 } };

describe('a plane', () => {
    it('has y up, and goes to the drawing and back', () => {
        expect(place(PLANE, { x: 2, y: 1 })).toEqual({ x: 180, y: 160 });
        expect(read(PLANE, place(PLANE, { x: -1.5, y: 3 }))).toEqual({ x: -1.5, y: 3 });
    });

    it('does not write a negative zero', () => {
        expect(pair({ x: -0.01, y: -1 })).toBe('(0.0, -1.0)');
    });
});

describe('the answers of the parking sensor', () => {
    const forward = towards(Math.PI / 2);
    const cone = minus({ x: -3, y: 4 }, { x: 0, y: 0 });

    it('are how far, how much ahead and how much to the left', () => {
        expect(lengthOf(cone)).toBe(5);
        expect(dot2(forward, cone)).toBeCloseTo(4);
        expect(cross2(forward, cone)).toBeCloseTo(3);
    });
});
