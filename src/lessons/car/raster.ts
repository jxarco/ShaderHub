/**
 * The way of a GPU from triangles to pixels, small enough to read. The figures of the lesson run it,
 * so what they show is calculated, and not drawn to look like it.
 */

export type Vec3 = [number, number, number];

export interface Mesh {
    /** In meters. X goes to the front of the car, Y up, and Z to its right side. */
    vertices: Vec3[];
    /** Three places of the list of vertices for each triangle. */
    triangles: [number, number, number][];
    /** The color of each triangle, from 0 to 1. */
    colors: Vec3[];
}

export interface Camera {
    /** Around the model and over it, in radians. */
    yaw: number;
    pitch: number;
    distance: number;
    /** How much it zooms: the distance to a screen that goes from -1 to 1 in height. */
    focal: number;
}

export interface Buffers {
    width: number;
    height: number;
    color: Uint8ClampedArray<ArrayBuffer>;
    /** How far the closest surface is, or Infinity. */
    depth: Float32Array;
    /** Which triangle each pixel shows, or -1. */
    triangle: Int32Array;
    /** How much light the surface of each pixel gets. */
    light: Float32Array;
}

export interface Point2 {
    x: number;
    y: number;
}

export const BACKGROUND: Vec3 = [0.125, 0.135, 0.165];
/** The middle of the car, which is what the camera looks at. */
export const MIDDLE = 0.73;

export const subtract = (a: Vec3, b: Vec3): Vec3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
export const dot = (a: Vec3, b: Vec3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
export const cross = (a: Vec3, b: Vec3): Vec3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
export function normalize(a: Vec3): Vec3 {
    const length = Math.hypot(...a) || 1;
    return [a[0] / length, a[1] / length, a[2] / length];
}

/** From the world to what the camera sees: to its right, up, and how far in front of it. */
export function toView([x, y, z]: Vec3, { yaw, pitch, distance }: Camera, offset: Vec3 = [0, 0, 0]): Vec3 {
    const [px, py, pz] = [x + offset[0], y + offset[1] - MIDDLE, z + offset[2]];
    const right = px * Math.cos(yaw) + pz * Math.sin(yaw);
    const near = -px * Math.sin(yaw) + pz * Math.cos(yaw);
    return [right, py * Math.cos(pitch) - near * Math.sin(pitch), distance - py * Math.sin(pitch) - near * Math.cos(pitch)];
}

/** The division that makes perspective, and then from there to pixels. */
export function toScreen([x, y, z]: Vec3, focal: number, width: number, height: number): Point2 {
    const scale = (focal * height) / 2;
    return { x: width / 2 + (x / z) * scale, y: height / 2 - (y / z) * scale };
}

/** Positive on one side of the line from a to b, negative on the other. It is also twice the area of the triangle a, b, p. */
export const edge = (a: Point2, b: Point2, p: Point2) => (b.x - a.x) * (p.y - a.y) - (b.y - a.y) * (p.x - a.x);

/** How much each corner weighs at a point. They add up to 1, and one is negative outside of the triangle. */
export function weights(a: Point2, b: Point2, c: Point2, p: Point2): Vec3 {
    const area = edge(a, b, c);
    return [edge(b, c, p) / area, edge(c, a, p) / area, edge(a, b, p) / area];
}

export const isInside = (w: Vec3) => w[0] >= 0 && w[1] >= 0 && w[2] >= 0;

export function createBuffers(width: number, height: number): Buffers {
    const size = width * height;
    const color = new Uint8ClampedArray(size * 4);
    color.set([...BACKGROUND.map((value) => value * 255), 255]);
    // Copies what is already there, twice as much each time
    for (let filled = 4; filled < color.length; filled *= 2) color.copyWithin(filled, 0, filled);
    return { width, height, color, depth: new Float32Array(size).fill(Infinity), triangle: new Int32Array(size).fill(-1), light: new Float32Array(size) };
}

/** It goes with the camera, so there is always light on the side that you see. */
const LIGHT = normalize([-0.45, 0.8, 0.6]);
export const AMBIENT = 0.25;

/** What the fragment shader of the lesson does. */
export const shade = (paint: Vec3, light: number): Vec3 => [paint[0] * light, paint[1] * light, paint[2] * light];

/** So the pixels exactly on an edge are not lost between two triangles. */
const ROUNDING = 1e-9;

/** Closer than this there is nothing to divide by. */
const NEAREST = 0.02;

interface ViewOptions {
    /** Without it, the last triangle always wins. */
    depthTest?: boolean;
    /** Only what is between both planes is drawn. */
    near?: number;
    far?: number;
    /** Towards the light, as the camera sees it: to its right, up, and towards it. */
    light?: Vec3;
    /** What the depth buffer keeps of each distance. All of it, unless it says something else. */
    keep?: (distance: number) => number;
}

/** What is left of a triangle in front of a plane: nothing, a triangle, or a piece with four corners. */
function clip(corners: Vec3[], near: number): Vec3[] {
    return corners.flatMap((corner, i) => {
        const next = corners[(i + 1) % corners.length];
        const inside = corner[2] >= near;
        if (inside === next[2] >= near) return inside ? [corner] : [];
        const t = (near - corner[2]) / (next[2] - corner[2]);
        const cut: Vec3 = [corner[0] + (next[0] - corner[0]) * t, corner[1] + (next[1] - corner[1]) * t, near];
        return inside ? [corner, cut] : [cut];
    });
}

/** Draws a model over what the buffers already have. */
export function draw(buffers: Buffers, mesh: Mesh, camera: Camera, { offset, depthTest }: { offset?: Vec3; depthTest?: boolean } = {}) {
    // The vertex shader: once for each vertex
    return drawView(buffers, mesh, mesh.vertices.map((vertex) => toView(vertex, camera, offset)), camera.focal, { depthTest });
}

/** The same, from where the camera sees each vertex. */
export function drawView(buffers: Buffers, { triangles, colors }: Pick<Mesh, 'triangles' | 'colors'>, view: Vec3[], focal: number, { depthTest = true, near = NEAREST, far = Infinity, light: towardsLight = LIGHT, keep = (distance) => distance }: ViewOptions = {}) {
    const { width, height } = buffers;
    triangles.forEach((corners, index) => {
        const whole = corners.map((i) => view[i]);
        // The other way around than in the world, because here the third number grows away from you
        const normal = normalize(cross(subtract(whole[2], whole[0]), subtract(whole[1], whole[0])));
        const light = AMBIENT + 0.85 * Math.max(0, dot([normal[0], normal[1], -normal[2]], towardsLight));
        const color = shade(colors[index], light);
        const piece = whole.every(([, , z]) => z >= near) ? whole : clip(whole, Math.max(near, NEAREST));
        for (let i = 2; i < piece.length; i++) fill([piece[0], piece[i - 1], piece[i]], index, light, color);
    });
    return buffers;

    function fill([va, vb, vc]: Vec3[], index: number, light: number, color: Vec3) {
        const [a, b, c] = [va, vb, vc].map((vertex) => toScreen(vertex, focal, width, height));
        if (Math.abs(edge(a, b, c)) < 1e-9) return;

        // The rasterizer: the pixels with their center inside, looking only around the triangle
        const left = Math.max(0, Math.floor(Math.min(a.x, b.x, c.x)));
        const right = Math.min(width - 1, Math.ceil(Math.max(a.x, b.x, c.x)));
        const top = Math.max(0, Math.floor(Math.min(a.y, b.y, c.y)));
        const bottom = Math.min(height - 1, Math.ceil(Math.max(a.y, b.y, c.y)));
        // From one pixel to the next, each weight always changes by the same amount
        const start = weights(a, b, c, { x: left + 0.5, y: top + 0.5 });
        const next = weights(a, b, c, { x: left + 1.5, y: top + 0.5 });
        const below = weights(a, b, c, { x: left + 0.5, y: top + 1.5 });
        const [stepA, stepB, stepC] = subtract(next, start);
        const [downA, downB, downC] = subtract(below, start);
        // What is linear on the screen is not the distance, but 1 / distance
        const [nearA, nearB, nearC] = [1 / va[2], 1 / vb[2], 1 / vc[2]];
        for (let y = top; y <= bottom; y++) {
            for (let x = left; x <= right; x++) {
                const column = x - left;
                const row = y - top;
                const wa = start[0] + column * stepA + row * downA;
                const wb = start[1] + column * stepB + row * downB;
                const wc = start[2] + column * stepC + row * downC;
                if (wa < -ROUNDING || wb < -ROUNDING || wc < -ROUNDING) continue;
                const i = y * width + x;
                const distance = 1 / (wa * nearA + wb * nearB + wc * nearC);
                if (distance > far) continue;
                const depth = keep(distance);
                if (depthTest && depth >= buffers.depth[i]) continue;
                buffers.depth[i] = depth;
                buffers.triangle[i] = index;
                buffers.light[i] = light;
                buffers.color[i * 4] = color[0] * 255;
                buffers.color[i * 4 + 1] = color[1] * 255;
                buffers.color[i * 4 + 2] = color[2] * 255;
            }
        }
    }
}

export const render = (width: number, height: number, mesh: Mesh, camera: Camera) => draw(createBuffers(width, height), mesh, camera);

/** The pixels that a model covers. */
export const covered = ({ triangle }: Buffers) => triangle.reduce((count, index) => count + Number(index >= 0), 0);
