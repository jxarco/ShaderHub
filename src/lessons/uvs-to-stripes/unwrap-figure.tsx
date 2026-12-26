import { useMemo, useState } from 'react';
import { Choice } from '../book/choice';
import { Controls } from '../book/control';
import { Handle, Label } from '../book/handle';
import { clamp, show } from '../book/plane';
import { Readout } from '../book/text';
import { createBuffers, draw, MIDDLE, toScreen, toView, type Camera, type Vec3 } from '../car/raster';
import { paintPixels, Screen, useTurn, VIEW } from '../car/screen';
import { onSphere, onTorus, sphereMesh, torusMesh } from '../space/models';

const [WIDTH, HEIGHT] = [320, 320];
/** The square with the image, in the drawing next to the model. */
const SHEET = { left: 44, top: 24, size: 236 };
const UP: Vec3 = [0, MIDDLE, 0];

const SHAPES = {
    torus: { name: 'Torus', mesh: torusMesh, at: onTorus, across: 'around the ring', up: 'around the tube' },
    sphere: { name: 'Ball', mesh: sphereMesh, at: onSphere, across: 'around the ball', up: 'from pole to pole' }
};
type Shape = keyof typeof SHAPES;

const PAINTS: Record<string, (u: number, v: number) => Vec3> = {
    uv: (u, v) => [u, v, 0],
    squares: (u, v) => ((Math.floor(u * 12) + Math.floor(v * 12)) % 2 ? [1, 0.45, 0.12] : [0.12, 0.2, 0.7])
};

/** A square sheet on one side, and the model that it wraps on the other. */
export function UnwrapFigure() {
    const [shape, setShape] = useState<Shape>('torus');
    const [paint, setPaint] = useState('uv');
    const [uv, setUv] = useState({ u: 0.8, v: 0.3 });
    const { turn, props } = useTurn();
    const { at, across, up } = SHAPES[shape];
    const camera: Camera = { yaw: turn.yaw - VIEW.yaw - 0.4, pitch: turn.pitch + 0.3, distance: 6, focal: 3.4 };
    const mesh = useMemo(() => {
        const mesh = SHAPES[shape].mesh();
        return { ...mesh, colors: mesh.uvs.map(([u, v]) => PAINTS[paint](u, v)) };
    }, [shape, paint]);

    const buffers = draw(createBuffers(WIDTH, HEIGHT), mesh, camera, { offset: UP });
    const seen = toView(at(uv.u, uv.v), camera, UP);
    const point = toScreen(seen, camera.focal, WIDTH, HEIGHT);
    const front = buffers.depth[clamp(Math.floor(point.y), 0, HEIGHT - 1) * WIDTH + clamp(Math.floor(point.x), 0, WIDTH - 1)];
    const hidden = seen[2] > front + 0.06;
    const move = (u: number, v: number) => setUv({ u: clamp(u, 0, 1), v: clamp(v, 0, 1) });
    const place = { x: SHEET.left + uv.u * SHEET.size, y: SHEET.top + (1 - uv.v) * SHEET.size };

    return (
        <>
            <div className="grid border-t sm:grid-cols-2">
                <svg viewBox="0 0 320 320" className="block w-full">
                    <SheetPicture paint={PAINTS[paint]} smooth={paint === 'uv'} />
                    <rect x={SHEET.left} y={SHEET.top} width={SHEET.size} height={SHEET.size} fill="none" stroke="var(--input)" />
                    <Label at={{ x: SHEET.left + SHEET.size / 2, y: SHEET.top + SHEET.size + 20 }}>{`u, ${across}`}</Label>
                    <text transform={`translate(${SHEET.left - 18} ${SHEET.top + SHEET.size / 2}) rotate(-90)`} textAnchor="middle" dominantBaseline="central" className="text-[13px] font-medium select-none" fill="var(--muted-foreground)">{`v, ${up}`}</text>
                    <Handle label="Point of the sheet" text={`u ${show(uv.u, 2)}, v ${show(uv.v, 2)}`} value={uv.u * 100} min={0} max={100} at={place} color="var(--foreground)" onDrag={({ x, y }) => move((x - SHEET.left) / SHEET.size, 1 - (y - SHEET.top) / SHEET.size)} onNudge={(right, up) => move(uv.u + right * 0.02, uv.v + up * 0.02)} />
                </svg>
                <div {...props} aria-label={`The ${SHAPES[shape].name.toLowerCase()}. Turn it with the arrow keys`}>
                    <Screen width={WIDTH} height={HEIGHT} label="The model with that sheet around it" paint={(context) => paintPixels(context, buffers)}>
                        <svg viewBox={`0 0 ${WIDTH} ${HEIGHT}`} className="pointer-events-none absolute inset-0 size-full">
                            <circle cx={point.x} cy={point.y} r={8} fill={hidden ? 'none' : '#ffffff'} stroke={hidden ? '#ffffff' : '#17181d'} strokeWidth={hidden ? 2 : 3} strokeDasharray={hidden ? '3 3' : undefined} />
                        </svg>
                    </Screen>
                </div>
            </div>
            <Controls>
                <Choice label="Model" options={Object.entries(SHAPES).map(([value, { name }]) => ({ value: value as Shape, name }))} value={shape} onChange={setShape} />
                <Choice
                    label="Sheet"
                    options={[
                        { value: 'uv', name: 'UVs as colors' },
                        { value: 'squares', name: 'Squares' }
                    ]}
                    value={paint}
                    onChange={setPaint}
                />
            </Controls>
            <Readout
                items={[
                    { label: 'uv.x, also called u', value: show(uv.u, 2), note: `How far ${across}` },
                    { label: 'uv.y, also called v', value: show(uv.v, 2), note: `How far ${up}` },
                    { label: 'Where it is in space', value: `(${at(uv.u, uv.v).map((value) => show(value, 1)).join(', ')})`, note: hidden ? 'On the side that you do not see' : 'Three numbers for a place of a surface that only needs two' }
                ]}
            />
        </>
    );
}

/** What the sheet has painted, with squares small enough. */
function SheetPicture({ paint, smooth }: { paint: (u: number, v: number) => Vec3; smooth: boolean }) {
    return useMemo(() => {
        const count = smooth ? 32 : 12;
        const size = SHEET.size / count;
        return (
            <g shapeRendering="crispEdges">
                {Array.from({ length: count * count }, (_, i) => {
                    const [column, row] = [i % count, Math.floor(i / count)];
                    const [r, g, b] = paint((column + 0.5) / count, (row + 0.5) / count);
                    return <rect key={i} x={SHEET.left + column * size} y={SHEET.top + SHEET.size - (row + 1) * size} width={size + 0.5} height={size + 0.5} fill={`rgb(${r * 255} ${g * 255} ${b * 255})`} />;
                })}
            </g>
        );
    }, [paint, smooth]);
}
