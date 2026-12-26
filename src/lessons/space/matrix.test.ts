import { describe, expect, it } from 'vitest';
import type { Vec3 } from '../car/raster';
import { apply, lookAt, moveBy, multiply, projectionMatrix, scaleBy, seenFrom, transform, turnAround, viewMatrix } from './matrix';

const close = (a: number[], b: number[]) => a.forEach((value, i) => expect(value).toBeCloseTo(b[i]));

describe('the matrices', () => {
    it('move, turn and scale', () => {
        close(apply(moveBy([1, 2, 3]), [1, 0, 0]), [2, 2, 3]);
        close(apply(turnAround('z', Math.PI / 2), [1, 0, 0]), [0, 1, 0]);
        close(apply(turnAround('y', Math.PI / 2), [0, 0, 1]), [1, 0, 0]);
        close(apply(scaleBy(2, 1, 1), [1, 1, 1]), [2, 1, 1]);
    });

    it('happen from right to left', () => {
        const [turn, move] = [turnAround('z', Math.PI / 2), moveBy([3, 0, 0])];
        close(apply(multiply(move, turn), [1, 0, 0]), [3, 1, 0]);
        close(apply(multiply(turn, move), [1, 0, 0]), [0, 4, 0]);
    });

    it('do not move a direction', () => close(transform(moveBy([5, 5, 5]), [0, 1, 0, 0]), [0, 1, 0, 0]));
});

describe('the camera', () => {
    const camera = lookAt([4, 3, 5], [0, 1, 0]);

    it('sees its target in the middle', () => {
        const [right, up, distance] = seenFrom(camera)([0, 1, 0]);
        close([right, up, distance], [0, 0, Math.hypot(4, 2, 5)]);
    });

    it('says the same with its matrix', () => {
        const point: Vec3 = [1, 2, -3];
        const [right, up, distance] = seenFrom(camera)(point);
        close(apply(viewMatrix(camera), point), [right, up, -distance]);
    });

    it('gives a depth from 0 to 1 between its planes', () => {
        const depth = (distance: number) => {
            const [, , z, w] = transform(projectionMatrix(1.5, 1.6, 0.5, 20), [0, 0, -distance, 1]);
            expect(w).toBeCloseTo(distance);
            return z / w;
        };
        expect(depth(0.5)).toBeCloseTo(0);
        expect(depth(20)).toBeCloseTo(1);
        expect(depth(1)).toBeGreaterThan(0.5);
    });
});
