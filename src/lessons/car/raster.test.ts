import { describe, expect, it } from 'vitest';
import { BLUE, carMesh } from './car';
import { covered, createBuffers, cross, dot, draw, isInside, render, subtract, toScreen, toView, weights, type Camera, type Mesh } from './raster';

const CAMERA: Camera = { yaw: -0.6, pitch: 0.3, distance: 6, focal: 2 };

describe('the car', () => {
    it('only uses vertices that exist, and all of them', () => {
        const { vertices, triangles, colors } = carMesh();
        expect(colors.length).toBe(triangles.length);
        expect(new Set(triangles.flat()).size).toBe(vertices.length);
        expect(Math.max(...triangles.flat())).toBe(vertices.length - 1);
    });

    it('has every triangle facing out', () => {
        const { vertices, triangles } = carMesh();
        for (const corners of triangles.slice(0, 124)) {
            const [a, b, c] = corners.map((i) => vertices[i]);
            const [x] = a;
            expect(dot(cross(subtract(b, a), subtract(c, a)), subtract(a, [x * 0.8, 0.58, 0]))).toBeGreaterThan(-0.02);
        }
    });
});

describe('the projection', () => {
    it('is half as big at twice the distance', () => {
        const height = (z: number) => 50 - toScreen([0, 1, z], 1, 100, 100).y;
        expect(height(4)).toBeCloseTo(height(2) / 2);
    });

    it('looks at the middle of the car', () => {
        const middle = toView([0, 0.73, 0], CAMERA);
        [0, 0, CAMERA.distance].forEach((value, i) => expect(middle[i]).toBeCloseTo(value));
    });
});

describe('the weights of a triangle', () => {
    const [a, b, c] = [{ x: 0, y: 0 }, { x: 10, y: 0 }, { x: 0, y: 10 }];

    it('add up to 1, and are 1 at each corner', () => {
        const w = weights(a, b, c, { x: 3, y: 2 });
        expect(w[0] + w[1] + w[2]).toBeCloseTo(1);
        weights(a, b, c, b).forEach((weight, i) => expect(weight).toBeCloseTo([0, 1, 0][i]));
    });

    it('do not depend on the order of the corners', () => {
        expect(isInside(weights(a, b, c, { x: 2, y: 2 }))).toBe(true);
        expect(isInside(weights(c, b, a, { x: 2, y: 2 }))).toBe(true);
        expect(isInside(weights(c, b, a, { x: 8, y: 8 }))).toBe(false);
    });
});

describe('drawing', () => {
    it('covers the pixels with their center inside', () => {
        // Half of a square of 4 by 4 pixels, seen from the front
        const mesh: Mesh = { vertices: [[-1, 1.73, 0], [1, 1.73, 0], [-1, -0.27, 0]], triangles: [[0, 1, 2]], colors: [[1, 1, 1]] };
        const { triangle } = render(4, 4, mesh, { yaw: 0, pitch: 0, distance: 1, focal: 1 });
        expect([0, 1, 2, 3].map((y) => [0, 1, 2, 3].filter((x) => triangle[y * 4 + x] === 0).length)).toEqual([4, 3, 2, 1]);
    });

    it('gives the same picture in any order, but only with the depth test', () => {
        const [one, other] = [carMesh(), carMesh(12, BLUE)];
        const both = (blueFirst: boolean, depthTest: boolean) => {
            const buffers = createBuffers(80, 50);
            const orange = () => draw(buffers, one, CAMERA, { depthTest });
            const blue = () => draw(buffers, other, CAMERA, { offset: [0.3, 0, -0.9], depthTest });
            (blueFirst ? [blue, orange] : [orange, blue]).forEach((run) => run());
            return buffers.color;
        };
        expect(both(true, true)).toEqual(both(false, true));
        expect(both(true, false)).not.toEqual(both(false, false));
    });

    it('has the light above', () => {
        const { light, triangle } = render(96, 60, carMesh(), { ...CAMERA, pitch: 1 });
        const roof = 30 * 96 + 48;
        expect(triangle[roof]).toBeGreaterThanOrEqual(0);
        expect(light[roof]).toBeGreaterThan(0.6);
    });

    it('draws a car of a reasonable size', () => {
        const pixels = covered(render(96, 60, carMesh(), CAMERA));
        expect(pixels).toBeGreaterThan(400);
        expect(pixels).toBeLessThan(1200);
    });
});
