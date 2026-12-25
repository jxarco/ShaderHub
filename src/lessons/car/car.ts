import { cross, dot, subtract, type Mesh, type Vec3 } from './raster';

export const ORANGE: Vec3 = [1, 0.45, 0.12];
export const BLUE: Vec3 = [0.25, 0.55, 1];
const GLASS: Vec3 = [0.2, 0.27, 0.36];
const TIRE: Vec3 = [0.07, 0.07, 0.08];
const RIM: Vec3 = [0.78, 0.79, 0.83];
export const HEADLIGHT: Vec3 = [1, 0.96, 0.82];
const TAILLIGHT: Vec3 = [0.85, 0.08, 0.1];

/** Slices of the body from the back to the front: where, and the height and half width of its sill, waist, shoulder and top. */
const SLICES: [number, ...[number, number][]][] = [
    [-2.02, [0.38, 0.68], [0.6, 0.79], [0.84, 0.74], [0.88, 0.66]],
    [-1.8, [0.27, 0.76], [0.58, 0.86], [0.93, 0.79], [0.98, 0.68]],
    [-1.3, [0.24, 0.78], [0.58, 0.88], [0.94, 0.81], [1.38, 0.57]],
    [-0.45, [0.22, 0.78], [0.57, 0.88], [0.93, 0.81], [1.46, 0.58]],
    [0.2, [0.22, 0.78], [0.56, 0.88], [0.91, 0.81], [1.4, 0.56]],
    [0.98, [0.22, 0.78], [0.55, 0.88], [0.88, 0.8], [0.93, 0.68]],
    [1.7, [0.24, 0.76], [0.52, 0.86], [0.77, 0.76], [0.81, 0.6]],
    [2.06, [0.32, 0.64], [0.47, 0.74], [0.62, 0.68], [0.64, 0.52]]
];
const [SILL, WAIST, SHOULDER, TOP] = [0, 1, 2, 3];
const WHEEL = { radius: 0.34, rim: 0.21, inner: 0.6, outer: 0.92, places: [-1.27, 1.29] };

/** A small car. Its wheels are as round as you want. */
export function carMesh(sides = 12, paint = ORANGE): Mesh {
    const vertices: Vec3[] = [];
    const triangles: Mesh['triangles'] = [];
    const colors: Vec3[] = [];

    const vertex = (...position: Vec3) => vertices.push(position) - 1;
    /** Every triangle turns the same way around seen from outside, so its normal points out. */
    const triangle = (center: Vec3, color: Vec3, a: number, b: number, c: number) => {
        const normal = cross(subtract(vertices[b], vertices[a]), subtract(vertices[c], vertices[a]));
        const out = dot(normal, subtract(vertices[a], center)) >= 0;
        triangles.push(out ? [a, b, c] : [a, c, b]);
        colors.push(color);
    };
    const quad = (center: Vec3, color: Vec3, a: number, b: number, c: number, d: number) => {
        triangle(center, color, a, b, c);
        triangle(center, color, a, c, d);
    };

    // The body, from one slice to the next
    const slices = SLICES.map(([x, ...points]) => ({ x, sides: [1, -1].map((side) => points.map(([y, z]) => vertex(x, y, z * side))) }));
    slices.slice(1).forEach((next, i) => {
        const last = slices[i];
        const center: Vec3 = [(last.x + next.x) / 2, 0.58, 0];
        const [cabin, screen] = [i >= 1 && i <= 4, i === 1 || i === 4];
        [0, 1].forEach((side) => {
            const [a, b] = [last.sides[side], next.sides[side]];
            quad(center, paint, a[SILL], b[SILL], b[WAIST], a[WAIST]);
            quad(center, paint, a[WAIST], b[WAIST], b[SHOULDER], a[SHOULDER]);
            quad(center, cabin ? GLASS : paint, a[SHOULDER], b[SHOULDER], b[TOP], a[TOP]);
        });
        const [[a, b], [c, d]] = [last.sides, next.sides];
        quad(center, screen ? GLASS : paint, a[TOP], c[TOP], d[TOP], b[TOP]);
        quad(center, paint, a[SILL], c[SILL], d[SILL], b[SILL]);
    });
    [slices[0], slices[slices.length - 1]].forEach(({ sides: [a, b] }) => {
        for (const row of [SILL, WAIST, SHOULDER]) quad([0, 0.58, 0], paint, a[row], a[row + 1], b[row + 1], b[row]);
    });

    // The lights, a bit out of the body, or they would fight with it for the same pixels
    const light = (color: Vec3, x: number, slope: number, bottom: number, top: number) => {
        for (const side of [1, -1]) {
            const corner = (y: number, z: number) => vertex(x + (y - bottom) * slope, y, z * side);
            quad([0, 0.58, 0], color, corner(bottom, 0.36), corner(bottom, 0.66), corner(top, 0.62), corner(top, 0.36));
        }
    };
    light(HEADLIGHT, 2.085, 0, 0.5, 0.6);
    light(TAILLIGHT, -2.045, 0, 0.66, 0.8);

    for (const x of WHEEL.places) {
        for (const side of [1, -1]) {
            const center: Vec3 = [x, WHEEL.radius, ((WHEEL.inner + WHEEL.outer) / 2) * side];
            const ring = (radius: number, z: number) =>
                Array.from({ length: sides }, (_, i) => {
                    const angle = ((i + 0.5) / sides) * Math.PI * 2;
                    return vertex(x + Math.sin(angle) * radius, WHEEL.radius - Math.cos(angle) * radius, z * side);
                });
            const [inner, outer, rim] = [ring(WHEEL.radius, WHEEL.inner), ring(WHEEL.radius, WHEEL.outer), ring(WHEEL.rim, WHEEL.outer)];
            const hub = vertex(x, WHEEL.radius, WHEEL.outer * side);
            for (let i = 0; i < sides; i++) {
                const next = (i + 1) % sides;
                quad(center, TIRE, inner[i], inner[next], outer[next], outer[i]);
                quad(center, TIRE, outer[i], outer[next], rim[next], rim[i]);
                triangle(center, RIM, rim[i], rim[next], hub);
            }
        }
    }
    return { vertices, triangles, colors };
}
