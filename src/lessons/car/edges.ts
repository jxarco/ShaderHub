import { toScreen, toView, type Buffers, type Camera, type Mesh, type Point2 } from './raster';

/** How long each piece of an edge is, in pixels. */
const PIECE = 6;

/** The pieces of the edges that nothing covers. They ask the depth buffer, as the first lesson explains. */
export function findEdges({ vertices, triangles }: Mesh, buffers: Buffers, camera: Camera, width: number, height: number) {
    const view = vertices.map((vertex) => toView(vertex, camera));
    const at = view.map((vertex) => toScreen(vertex, camera.focal, width, height));
    const pieces: [Point2, Point2][] = [];
    const done = new Set<string>();
    for (const i of new Set(buffers.triangle)) {
        if (i < 0) continue;
        triangles[i].forEach((a, corner) => {
            const b = triangles[i][(corner + 1) % 3];
            const name = `${Math.min(a, b)}-${Math.max(a, b)}`;
            if (done.has(name)) return;
            done.add(name);
            const count = Math.ceil(Math.hypot(at[a].x - at[b].x, at[a].y - at[b].y) / PIECE);
            const along = (t: number) => ({ x: at[a].x + (at[b].x - at[a].x) * t, y: at[a].y + (at[b].y - at[a].y) * t });
            for (let piece = 0; piece < count; piece++) {
                const t = (piece + 0.5) / count;
                const { x, y } = along(t);
                const depth = 1 / ((1 - t) / view[a][2] + t / view[b][2]);
                const pixel = Math.floor((y / height) * buffers.height) * buffers.width + Math.floor((x / width) * buffers.width);
                if (depth <= (buffers.depth[pixel] ?? Infinity) + 0.05) pieces.push([along(piece / count), along((piece + 1) / count)]);
            }
        });
    }
    return pieces;
}
