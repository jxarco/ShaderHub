import type { Vec3 } from '../car/raster';
import { Arrow } from '../book/handle';
import type { Viewpoint } from './matrix';
import { onScreen } from './stage';

export interface SpaceArrow {
    from: Vec3;
    to: Vec3;
    color: string;
    name?: string;
}

/** The colors of x, y and z in every 3D program. They are always on a dark picture. */
export const [X, Y, Z] = ['#ff6b6b', '#5fd37a', '#6aa8ff'];

/** Arrows of the world over its picture. They are never hidden. */
export function SpaceArrows({ arrows, viewpoint, focal, width, height }: { arrows: SpaceArrow[]; viewpoint: Viewpoint; focal: number; width: number; height: number }) {
    return (
        <svg viewBox={`0 0 ${width} ${height}`} className="pointer-events-none absolute inset-0 size-full">
            {arrows.map(({ from, to, color, name }, i) => {
                const [a, b] = [from, to].map((point) => onScreen(point, viewpoint, focal, width, height));
                if (!a || !b) return null;
                const length = Math.hypot(b.x - a.x, b.y - a.y) || 1;
                return (
                    <g key={i}>
                        <Arrow from={a} to={b} color={color} width={3} />
                        {name && (
                            <text x={b.x + ((b.x - a.x) / length) * 12} y={b.y + ((b.y - a.y) / length) * 12} textAnchor="middle" dominantBaseline="central" className="text-[13px] font-semibold select-none" fill={color} stroke="#17181d" strokeWidth={3} paintOrder="stroke">
                                {name}
                            </text>
                        )}
                    </g>
                );
            })}
        </svg>
    );
}

/** Lines of the world over its picture, such as the edges of a box. */
export function SpaceLines({ lines, color, viewpoint, focal, width, height }: { lines: [Vec3, Vec3][]; color: string; viewpoint: Viewpoint; focal: number; width: number; height: number }) {
    const paths = lines.flatMap((line) => {
        const [a, b] = line.map((point) => onScreen(point, viewpoint, focal, width, height));
        return a && b ? [`M${a.x.toFixed(1)} ${a.y.toFixed(1)}L${b.x.toFixed(1)} ${b.y.toFixed(1)}`] : [];
    });
    return (
        <svg viewBox={`0 0 ${width} ${height}`} className="pointer-events-none absolute inset-0 size-full">
            <path d={paths.join('')} stroke={color} strokeWidth={1.75} strokeLinecap="round" fill="none" />
        </svg>
    );
}
