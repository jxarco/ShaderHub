import { place, type Plane, type Vec2 } from '../book/plane';
import { carMesh } from '../car/car';
import { Cone, FlatCar } from '../car/flat-car';
import type { Vec3 } from '../car/raster';
import { moveBy } from '../space/matrix';
import { coneMesh, floorMesh } from '../space/models';
import type { Thing } from '../space/stage';

/** The place where the figures of this lesson are filmed: a car, and some cones to tell where things are. */

/** Behind the cameras that look along x, so they do not film the dark side. */
export const SUN: Vec3 = [-0.7, 0.8, 0.45];

/** Seen from above, up on the paper is away from you, which is -z in the world. */
export const inWorld = ({ x, y }: Vec2, height = 0): Vec3 => [x, height, -y];

export const CONES: Vec2[] = [
    { x: -3.5, y: 2 },
    { x: 3.6, y: 2.4 },
    { x: 0.6, y: 4 },
    { x: 3.2, y: -2 }
];

export function filmSet(cones = CONES, coneHeight = 1): Thing[] {
    const cone = coneMesh(coneHeight);
    return [{ mesh: floorMesh(10) }, { mesh: carMesh() }, ...cones.map((at) => ({ mesh: cone, place: moveBy(inWorld(at)) }))];
}

/** The same place, from above. */
export function FlatSet({ plane }: { plane: Plane }) {
    const car = place(plane, { x: 0, y: 0 });
    return (
        <>
            <FlatCar side="above" x={car.x} y={car.y} scale={plane.unit} />
            {CONES.map((at, i) => {
                const { x, y } = place(plane, at);
                return <Cone key={i} x={x} y={y} scale={plane.unit * 1.4} />;
            })}
        </>
    );
}

/** A camera from above, and what it sees. The angle is where it looks, and the half is half of what it sees, both in radians. */
export function FlatCamera({ plane, at, angle, half, near = 0, far = 30, color = 'var(--inspect)' }: { plane: Plane; at: Vec2; angle: number; half: number; near?: number; far?: number; color?: string }) {
    const corner = (distance: number, side: number) => {
        // The planes are flat, so their corners are further away than their middle
        const { x, y } = place(plane, { x: at.x + (distance * Math.cos(angle + side * half)) / Math.cos(half), y: at.y + (distance * Math.sin(angle + side * half)) / Math.cos(half) });
        return `${x.toFixed(1)},${y.toFixed(1)}`;
    };
    const { x, y } = place(plane, at);
    return (
        <>
            <polygon points={[corner(near, 1), corner(far, 1), corner(far, -1), corner(near, -1)].join(' ')} fill={color} fillOpacity={0.13} stroke={color} strokeWidth={1.5} strokeLinejoin="round" />
            <g transform={`translate(${x} ${y}) rotate(${(-angle * 180) / Math.PI})`}>
                <path d="M-22 -8 h15 v16 h-15 z M-7 0 l9 -7 v14 z" fill="var(--foreground)" stroke="var(--card)" strokeWidth={1.5} strokeLinejoin="round" />
            </g>
        </>
    );
}
