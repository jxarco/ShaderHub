import { createBuffers, dot, drawView, normalize, toScreen, type Buffers, type Mesh, type Point2, type Vec3 } from '../car/raster';
import { apply, seenFrom, type Matrix, type Viewpoint } from './matrix';

/** Something in the world: a model, and the matrix that puts it there. */
export interface Thing {
    mesh: Mesh;
    place?: Matrix;
}

interface Options {
    near?: number;
    far?: number;
    keep?: (distance: number) => number;
    depthTest?: boolean;
    /** Towards the sun, in the world. */
    sun?: Vec3;
}

/** It stays in the world, so what turns changes its light. */
const SUN: Vec3 = [0.5, 0.9, 0.35];

/** Draws some models from a point of view, one after another. */
export function drawStage(width: number, height: number, things: Thing[], viewpoint: Viewpoint, focal: number, { sun = SUN, ...options }: Options = {}): Buffers {
    const buffers = createBuffers(width, height);
    const see = seenFrom(viewpoint);
    const towards = normalize(sun);
    const light: Vec3 = [dot(towards, viewpoint.right), dot(towards, viewpoint.up), -dot(towards, viewpoint.forward)];
    for (const { mesh, place } of things) {
        const view = mesh.vertices.map((vertex) => see(place ? apply(place, vertex) : vertex));
        drawView(buffers, mesh, view, focal, { ...options, light });
    }
    return buffers;
}

/** Where a point of the world is in the picture, or null if it is behind. */
export function onScreen(point: Vec3, viewpoint: Viewpoint, focal: number, width: number, height: number): Point2 | null {
    const seen = seenFrom(viewpoint)(point);
    return seen[2] > 0.05 ? toScreen(seen, focal, width, height) : null;
}
