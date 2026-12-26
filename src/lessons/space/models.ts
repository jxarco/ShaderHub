import type { Mesh, Vec3 } from '../car/raster';

/** Models for the figures, with Y up, like the car. */

export interface UvMesh extends Mesh {
    /** The middle of each triangle in the image. */
    uvs: [number, number][];
}

const TAU = Math.PI * 2;

/** A square of paper, with as many folds as it needs, and where each point of it goes. */
function wrap(columns: number, rows: number, at: (u: number, v: number) => Vec3): UvMesh {
    const vertices: Vec3[] = [];
    const triangles: Mesh['triangles'] = [];
    const uvs: UvMesh['uvs'] = [];
    for (let j = 0; j <= rows; j++) for (let i = 0; i <= columns; i++) vertices.push(at(i / columns, j / rows));
    for (let j = 0; j < rows; j++) {
        for (let i = 0; i < columns; i++) {
            const a = j * (columns + 1) + i;
            const b = a + columns + 1;
            triangles.push([a, a + 1, b], [b, a + 1, b + 1]);
            const middle: [number, number] = [(i + 0.5) / columns, (j + 0.5) / rows];
            uvs.push(middle, middle);
        }
    }
    return { vertices, triangles, colors: triangles.map(() => [1, 1, 1]), uvs };
}

/** The same shapes as the models of the editor. */
export const onTorus = (u: number, v: number): Vec3 => {
    const ring = 1 + 0.42 * Math.cos(v * TAU);
    return [ring * Math.cos(u * TAU), 0.42 * Math.sin(v * TAU), -ring * Math.sin(u * TAU)];
};
export const onSphere = (u: number, v: number): Vec3 => {
    const tilt = (v - 0.5) * Math.PI;
    return [1.15 * Math.cos(tilt) * Math.cos(u * TAU), 1.15 * Math.sin(tilt), -1.15 * Math.cos(tilt) * Math.sin(u * TAU)];
};
export const torusMesh = () => wrap(72, 24, onTorus);
export const sphereMesh = () => wrap(48, 24, onSphere);

/** A floor of square tiles in two colors, each one of a meter. */
export function floorMesh(half: number, colors: [Vec3, Vec3] = [[0.3, 0.32, 0.38], [0.36, 0.38, 0.45]]): Mesh {
    const size = half * 2;
    const { vertices, triangles } = wrap(size, size, (u, v) => [(u - 0.5) * size, 0, (0.5 - v) * size]);
    return { vertices, triangles, colors: triangles.map((_, i) => colors[(Math.floor(i / 2 / size) + (Math.floor(i / 2) % size)) % 2]) };
}

const [RED, WHITE]: Vec3[] = [
    [0.91, 0.34, 0.23],
    [0.95, 0.95, 0.95]
];

/** A traffic cone, a bit taller than a real one so it can be seen from far away. */
export function coneMesh(height = 1, sides = 16): Mesh {
    const rings = [0, 0.35, 0.65, 1];
    const { vertices, triangles } = wrap(sides, 3, (u, v) => {
        const t = rings[Math.round(v * 3)];
        const radius = (0.32 * (1 - t) + 0.05 * t) * height;
        return [Math.cos(u * TAU) * radius, 0.06 * height + t * height * 0.94, -Math.sin(u * TAU) * radius];
    });
    const colors = triangles.map((_, i) => (Math.floor(i / 2 / sides) === 1 ? WHITE : RED));
    // Its base
    const [side, top] = [0.42 * height, 0.06 * height];
    const first = vertices.length;
    for (const y of [0, top]) for (const [x, z] of [[1, 1], [1, -1], [-1, -1], [-1, 1]]) vertices.push([x * side, y, z * side]);
    const quad = (a: number, b: number, c: number, d: number) => {
        triangles.push([first + a, first + b, first + c], [first + a, first + c, first + d]);
        colors.push(RED, RED);
    };
    quad(4, 5, 6, 7);
    for (let i = 0; i < 4; i++) quad(i, (i + 1) % 4, ((i + 1) % 4) + 4, i + 4);
    return { vertices, triangles, colors };
}
