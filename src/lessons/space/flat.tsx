import type { ReactNode } from 'react';
import type { Plane, Vec2 } from '../book/plane';

/** What happens to a drawing on a plane: where 1 to the right goes, where 1 up goes, and how much it moves. */
export interface Flat {
    right: Vec2;
    up: Vec2;
    move: Vec2;
}

export const STILL: Flat = { right: { x: 1, y: 0 }, up: { x: 0, y: 1 }, move: { x: 0, y: 0 } };

export const flatTurn = (angle: number, move: Vec2 = STILL.move): Flat => ({ right: { x: Math.cos(angle), y: Math.sin(angle) }, up: { x: -Math.sin(angle), y: Math.cos(angle) }, move });

export const flatApply = ({ right, up, move }: Flat, { x, y }: Vec2): Vec2 => ({ x: right.x * x + up.x * y + move.x, y: right.y * x + up.y * y + move.y });

/** Puts what it has inside, drawn in meters around the zero, where the transformation says. */
export function Placed({ plane: { unit, origin }, by: { right, up, move }, opacity, children }: { plane: Plane; by: Flat; opacity?: number; children: ReactNode }) {
    // The y of a drawing grows down
    const numbers = [right.x * unit, -right.y * unit, -up.x * unit, up.y * unit, origin.x + move.x * unit, origin.y - move.y * unit];
    return (
        <g transform={`matrix(${numbers.map((value) => value.toFixed(4)).join(' ')})`} opacity={opacity}>
            {children}
        </g>
    );
}
