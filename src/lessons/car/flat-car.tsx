import { useMemo } from 'react';
import { carMesh, HEADLIGHT, ORANGE } from './car';
import { cross, normalize, shade, subtract, type Vec3 } from './raster';
import { css } from './screen';

/** The car without perspective, for the drawings. In meters: its front is at 2.06, and it is 1.46 tall. */
export type Side = 'above' | 'side' | 'front';

/** Which axes are on the paper, and which one looks at you. The y of a drawing grows down. */
const PROJECTIONS: Record<Side, { place: (vertex: Vec3) => [number, number]; near: (vertex: Vec3) => number }> = {
    above: { place: ([x, , z]) => [x, z], near: ([, y]) => y },
    side: { place: ([x, y]) => [x, -y], near: ([, , z]) => z },
    front: { place: ([, y, z]) => [-z, -y], near: ([x]) => x }
};

interface Shape {
    points: string;
    fill: string;
    isLight: boolean;
}

function flatten(side: Side, paint: Vec3, wheels: boolean): Shape[] {
    const { vertices, triangles, colors } = carMesh(wheels ? 14 : 0, paint);
    const { place, near } = PROJECTIONS[side];
    return triangles
        .map((corners, i) => {
            const [a, b, c] = corners.map((corner) => vertices[corner]);
            const normal = normalize(cross(subtract(b, a), subtract(c, a)));
            const facing = near(normal);
            const light = 0.45 + 0.4 * facing + 0.25 * Math.max(0, normal[1]);
            return { facing, depth: near(a) + near(b) + near(c), points: [a, b, c].map((vertex) => place(vertex).map((value) => value.toFixed(3)).join(',')).join(' '), fill: css(shade(colors[i], light)), isLight: colors[i] === HEADLIGHT };
        })
        .filter(({ facing }) => facing > 0.02)
        .toSorted((a, b) => a.depth - b.depth);
}

interface Props {
    side: Side;
    /** Where its middle is, on the ground, and how much of the drawing is one meter. */
    x: number;
    y: number;
    scale: number;
    /** In radians, counterclockwise. */
    angle?: number;
    paint?: Vec3;
    /** The ones that turn are drawn apart. */
    wheels?: boolean;
    /** From 0 to 1. */
    headlights?: number;
}

export function FlatCar({ side, x, y, scale, angle = 0, paint = ORANGE, wheels = true, headlights }: Props) {
    const shapes = useMemo(() => flatten(side, paint, wheels), [side, paint, wheels]);
    // The same elements while only its place changes, or a figure that moves would go over all of them in each frame
    const drawing = useMemo(
        () =>
            shapes.map(({ points, fill, isLight }, i) => {
                const color = isLight && headlights !== undefined ? css([0.25 + 0.75 * headlights, 0.24 + 0.72 * headlights, 0.2 + 0.55 * headlights]) : fill;
                // The outline of each triangle hides the seams between them
                return <polygon key={i} points={points} fill={color} stroke={color} strokeWidth={0.015} strokeLinejoin="round" />;
            }),
        [shapes, headlights]
    );
    return (
        <g transform={`translate(${x} ${y}) rotate(${(-angle * 180) / Math.PI}) scale(${scale})`} className="pointer-events-none">
            {drawing}
        </g>
    );
}

const SPOKES = [0, 1, 2, 3, 4].map((i) => (i / 5) * Math.PI * 2);

/** A wheel from its side, with a radius of 1. Positive angles turn it counterclockwise. */
export function Wheel({ x, y, radius, angle }: { x: number; y: number; radius: number; angle: number }) {
    return (
        <g transform={`translate(${x} ${y}) rotate(${(-angle * 180) / Math.PI}) scale(${radius})`} className="pointer-events-none">
            <circle r={0.98} fill="#1d1e22" stroke="#565963" strokeWidth={0.04} />
            <circle r={0.7} fill="#c9cad2" />
            <circle r={0.58} fill="#3a3c44" />
            {SPOKES.map((spoke) => (
                <line key={spoke} x1={0} y1={0} x2={Math.cos(spoke) * 0.62} y2={Math.sin(spoke) * 0.62} stroke="#c9cad2" strokeWidth={0.15} />
            ))}
            <circle r={0.16} fill="#c9cad2" />
        </g>
    );
}

/** A traffic cone from above. */
export const Cone = ({ x, y, scale }: { x: number; y: number; scale: number }) => (
    <g transform={`translate(${x} ${y}) scale(${scale})`} className="pointer-events-none">
        <rect x={-0.42} y={-0.42} width={0.84} height={0.84} rx={0.1} fill="#c4232b" />
        <circle r={0.33} fill="#e8573a" />
        <circle r={0.22} fill="#ffffff" />
        <circle r={0.12} fill="#e8573a" />
    </g>
);
