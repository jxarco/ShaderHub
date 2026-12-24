import type { ModelName } from '@/format/project';

/** Built-in models. Triangles are counter-clockwise seen from outside. */

export interface Geometry {
    /** position (3), normal (3), uv (2), tangent (4) */
    vertices: Float32Array<ArrayBuffer>;
    indices: Uint32Array<ArrayBuffer>;
}

export const VERTEX_FLOATS = 12;

/** The tangent goes where u grows. The last number is always 1: v grows along cross(normal, tangent). */
type Vertex = [x: number, y: number, z: number, nx: number, ny: number, nz: number, u: number, v: number, tx: number, ty: number, tz: number, tw: 1];

/** A (columns x rows) grid of quads. `at` receives u and v from 0 to 1. */
function grid(columns: number, rows: number, at: (u: number, v: number) => Vertex) {
    const vertices: number[] = [];
    const indices: number[] = [];
    for (let j = 0; j <= rows; j++) {
        for (let i = 0; i <= columns; i++) vertices.push(...at(i / columns, j / rows));
    }
    for (let j = 0; j < rows; j++) {
        for (let i = 0; i < columns; i++) {
            const a = j * (columns + 1) + i;
            const b = a + columns + 1;
            indices.push(a, a + 1, b, b, a + 1, b + 1);
        }
    }
    return { vertices, indices };
}

const TAU = Math.PI * 2;

function torus(radius = 1, tube = 0.42) {
    return grid(128, 48, (u, v) => {
        const [a, b] = [u * TAU, v * TAU];
        const [nx, ny, nz] = [Math.cos(b) * Math.cos(a), Math.sin(b), -Math.cos(b) * Math.sin(a)];
        return [radius * Math.cos(a) + tube * nx, tube * ny, -radius * Math.sin(a) + tube * nz, nx, ny, nz, u, v, -Math.sin(a), 0, -Math.cos(a), 1];
    });
}

function sphere(radius = 1.15) {
    return grid(96, 48, (u, v) => {
        const [a, b] = [u * TAU, (v - 0.5) * Math.PI];
        const [nx, ny, nz] = [Math.cos(b) * Math.cos(a), Math.sin(b), -Math.cos(b) * Math.sin(a)];
        return [radius * nx, radius * ny, radius * nz, nx, ny, nz, u, v, -Math.sin(a), 0, -Math.cos(a), 1];
    });
}

function plane(half = 1.3) {
    return grid(32, 32, (u, v) => [(u * 2 - 1) * half, (v * 2 - 1) * half, 0, 0, 0, 1, u, v, 1, 0, 0, 1]);
}

function cube(half = 0.85) {
    // Each face: normal, then the directions in which u and v grow (u x v = normal)
    const faces = [
        [[1, 0, 0], [0, 0, -1], [0, 1, 0]],
        [[-1, 0, 0], [0, 0, 1], [0, 1, 0]],
        [[0, 1, 0], [1, 0, 0], [0, 0, -1]],
        [[0, -1, 0], [1, 0, 0], [0, 0, 1]],
        [[0, 0, 1], [1, 0, 0], [0, 1, 0]],
        [[0, 0, -1], [-1, 0, 0], [0, 1, 0]]
    ];
    const vertices: number[] = [];
    const indices: number[] = [];
    for (const [n, du, dv] of faces) {
        const offset = vertices.length / VERTEX_FLOATS;
        const face = grid(1, 1, (u, v) => {
            const position = [0, 1, 2].map((k) => (n[k] + du[k] * (u * 2 - 1) + dv[k] * (v * 2 - 1)) * half);
            return [...position, ...n, u, v, ...du, 1] as Vertex;
        });
        vertices.push(...face.vertices);
        indices.push(...face.indices.map((index) => index + offset));
    }
    return { vertices, indices };
}

const BUILDERS: Record<ModelName, () => { vertices: number[]; indices: number[] }> = { torus, sphere, cube, plane };

export function createGeometry(model: ModelName): Geometry {
    const { vertices, indices } = BUILDERS[model]();
    return { vertices: new Float32Array(vertices), indices: new Uint32Array(indices) };
}
