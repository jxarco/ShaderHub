import { cross, dot, normalize, subtract, type Vec3 } from '../car/raster';

/** Tables of 4 by 4, by rows, as they are written on paper. Points go on their right side. */
export type Matrix = number[][];
export type Axis = 'x' | 'y' | 'z';

export const moveBy = ([x, y, z]: Vec3): Matrix => [
    [1, 0, 0, x],
    [0, 1, 0, y],
    [0, 0, 1, z],
    [0, 0, 0, 1]
];
export const scaleBy = (x: number, y = x, z = x): Matrix => [
    [x, 0, 0, 0],
    [0, y, 0, 0],
    [0, 0, z, 0],
    [0, 0, 0, 1]
];

/** Counterclockwise when the axis points at you. */
export function turnAround(axis: Axis, angle: number): Matrix {
    const [c, s] = [Math.cos(angle), Math.sin(angle)];
    if (axis === 'x') return [[1, 0, 0, 0], [0, c, -s, 0], [0, s, c, 0], [0, 0, 0, 1]];
    if (axis === 'y') return [[c, 0, s, 0], [0, 1, 0, 0], [-s, 0, c, 0], [0, 0, 0, 1]];
    return [[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]];
}

/** The last one is the first to happen. */
export const multiply = (...matrices: Matrix[]): Matrix => matrices.reduce((a, b) => a.map((row) => b[0].map((_, column) => row.reduce((sum, value, i) => sum + value * b[i][column], 0))));

/** All of its numbers, with the fourth one. */
export const transform = (matrix: Matrix, vector: number[]): number[] => matrix.map((row) => row.reduce((sum, value, i) => sum + value * vector[i], 0));

/** Where a point goes. */
export const apply = (matrix: Matrix, [x, y, z]: Vec3): Vec3 => transform(matrix, [x, y, z, 1]).slice(0, 3) as Vec3;

/** Someone who looks at the world, with three arrows of length 1. */
export interface Viewpoint {
    position: Vec3;
    right: Vec3;
    up: Vec3;
    forward: Vec3;
}

export function lookAt(position: Vec3, target: Vec3): Viewpoint {
    const forward = normalize(subtract(target, position));
    const right = normalize(cross(forward, [0, 1, 0]));
    return { position, right, up: cross(right, forward), forward };
}

/** Around a point, and over it. */
export function orbit(yaw: number, pitch: number, distance: number, target: Vec3): Viewpoint {
    const [side, height, back] = [Math.sin(yaw) * Math.cos(pitch), Math.sin(pitch), Math.cos(yaw) * Math.cos(pitch)];
    return lookAt([target[0] + side * distance, target[1] + height * distance, target[2] + back * distance], target);
}

/** From the world to how far to the right, up and in front of someone. */
export function seenFrom({ position, right, up, forward }: Viewpoint) {
    return (point: Vec3): Vec3 => {
        const way = subtract(point, position);
        return [dot(way, right), dot(way, up), dot(way, forward)];
    };
}

/** The view matrix, as in OpenGL and in this site: what is in front has a negative z. */
export const viewMatrix = ({ position, right, up, forward }: Viewpoint): Matrix => [
    [...right, -dot(right, position)],
    [...up, -dot(up, position)],
    [...forward.map((value) => -value), dot(forward, position)],
    [0, 0, 0, 1]
];

/** The projection matrix, with a depth that goes from 0 to 1. The focal is the distance to a screen that goes from -1 to 1 in height. */
export const projectionMatrix = (focal: number, aspect: number, near: number, far: number): Matrix => [
    [focal / aspect, 0, 0, 0],
    [0, focal, 0, 0],
    [0, 0, far / (near - far), (far * near) / (near - far)],
    [0, 0, -1, 0]
];
