import { useMemo, useState } from 'react';
import { cn } from '@/lib/utils';
import { show } from '../book/plane';
import { carMesh } from '../car/car';
import type { Mesh, Vec3 } from '../car/raster';
import { paintPixels, Screen, useTurn, VIEW } from '../car/screen';
import { SpaceArrows, SpaceLines, X, Y, Z, type SpaceArrow } from '../space/arrows';
import { apply, lookAt, moveBy, multiply, orbit, projectionMatrix, transform, turnAround, viewMatrix } from '../space/matrix';
import { coneMesh, floorMesh } from '../space/models';
import { drawStage, onScreen, type Thing } from '../space/stage';

const [WIDTH, HEIGHT] = [480, 270];
const ASPECT = WIDTH / HEIGHT;
const [NEAR, FAR] = [3, 11];
const FOCAL = 2.1;
const OUTSIDE = 2.4;
const MODEL = multiply(moveBy([1.2, 0, -0.8]), turnAround('y', -0.6));
const EYE = lookAt([-1.6, 2.4, 5.6], [0.6, 0.6, -0.8]);
const CONES = [moveBy([-2.4, 0, -1.2]), moveBy([3.4, 0, -3.4])];
/** The front of its roof, on the right side. */
const POINT: Vec3 = [0.35, 1.42, 0.5];

const inView = viewMatrix(EYE);
const toClip = projectionMatrix(FOCAL, ASPECT, NEAR, FAR);
const world = apply(MODEL, POINT);
const view = apply(inView, world);
const clip = transform(toClip, [...view, 1]);
const ndc = clip.slice(0, 3).map((value) => value / clip[3]) as Vec3;
const pixel = [((ndc[0] + 1) / 2) * 1920, ((1 - ndc[1]) / 2) * 1080];

/** From the world to the cube, which is drawn a bit wider so its things look like themselves. */
const intoCube = (point: Vec3): Vec3 => {
    const [x, y, z, w] = transform(toClip, [...apply(inView, point), 1]);
    return [(x / w) * 1.6, y / w, 1 - (z / w) * 2];
};
/** The eight corners of what the camera sees, and the lines that join them. */
const CORNERS = [0, 1].flatMap((far) => [[-1, -1], [1, -1], [1, 1], [-1, 1]].map(([x, y]) => ({ x, y, far })));
const EDGES = CORNERS.flatMap((a, i) => CORNERS.slice(i + 1).flatMap((b) => (Number(a.x !== b.x) + Number(a.y !== b.y) + Number(a.far !== b.far) === 1 ? [[a, b]] : [])));
const frustum = EDGES.map((line) =>
    line.map(({ x, y, far }): Vec3 => {
        const distance = far ? FAR : NEAR;
        return EYE.position.map((value, i) => value + EYE.forward[i] * distance + (EYE.right[i] * x * ASPECT * distance) / FOCAL + (EYE.up[i] * y * distance) / FOCAL) as Vec3;
    })
) as [Vec3, Vec3][];
const cube = EDGES.map((line) => line.map(({ x, y, far }): Vec3 => [x * 1.6, y, far ? -1 : 1])) as [Vec3, Vec3][];

const list = (values: number[], digits = 2) => `(${values.map((value) => show(value, digits)).join(', ')})`;
const STEPS = [
    { name: 'Object', numbers: list(POINT), how: 'As it was modeled, from the middle of the car' },
    { name: 'World', numbers: list(world), how: 'Times the model matrix. Now it is somewhere' },
    { name: 'View', numbers: list(view), how: 'Times the view matrix. Now the center is the camera' },
    { name: 'Clip', numbers: list(clip), how: 'Times the projection matrix. The last number is the distance' },
    { name: 'NDC', numbers: list(ndc), how: 'Divided by the last number. The pyramid is now a box' },
    { name: 'Screen', numbers: list(pixel, 0), how: 'Stretched to the pixels of a screen of 1920 by 1080' }
];

const axesAt = (from: Vec3, [x, y, z]: Vec3[], size = 1.6): SpaceArrow[] =>
    [x, y, z].map((axis, i) => ({ from, to: axis.map((value, j) => from[j] + value * size) as Vec3, color: [X, Y, Z][i], name: 'xyz'[i] }));
const STRAIGHT: Vec3[] = [
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1]
];

/** A point of the car, from its model to a pixel. */
export function TripFigure() {
    const [step, setStep] = useState(0);
    const { turn, props } = useTurn();
    const { things, alone, squashed } = useMemo(() => {
        const [car, cone] = [carMesh(), coneMesh(1.1)];
        const things: Thing[] = [{ mesh: floorMesh(6) }, { mesh: car, place: MODEL }, ...CONES.map((place) => ({ mesh: cone, place }))];
        const squash = ({ mesh, place }: Thing): Mesh => ({ ...mesh, vertices: mesh.vertices.map((vertex) => intoCube(place ? apply(place, vertex) : vertex)) });
        // Without the floor, because a part of it is behind the camera
        return { things, alone: [{ mesh: car }], squashed: things.slice(1).map((thing) => ({ mesh: squash(thing) })) };
    }, []);
    const { name } = STEPS[step];
    const [yaw, pitch] = [turn.yaw - VIEW.yaw, turn.pitch - VIEW.pitch];
    const around = {
        Object: orbit(yaw + 0.6, pitch + 0.35, 9, [0, 0.6, 0]),
        World: orbit(yaw + 1, pitch + 0.45, 15, [0, 0.8, 0.8]),
        Clip: orbit(yaw + 1, pitch + 0.5, 25, [1, -0.3, -1]),
        NDC: orbit(yaw + 0.55, pitch + 0.3, 6.4, [0, 0, 0])
    };
    const scenes: Record<string, { things: Thing[]; from: typeof EYE; focal?: number; point: Vec3; arrows?: SpaceArrow[]; lines?: [Vec3, Vec3][] }> = {
        Object: { things: alone, from: around.Object, point: POINT, arrows: axesAt([0, 0, 0], STRAIGHT, 2.4) },
        World: { things, from: around.World, point: world, arrows: axesAt([0, 0, 0], STRAIGHT, 2.4) },
        View: { things, from: around.World, point: world, arrows: axesAt(EYE.position, [EYE.right, EYE.up, EYE.forward.map((value) => -value) as Vec3], 2) },
        Clip: { things, from: around.Clip, point: world, lines: frustum },
        NDC: { things: squashed, from: around.NDC, point: intoCube(world), lines: cube },
        Screen: { things, from: EYE, focal: FOCAL, point: world }
    };
    const { things: shown, from, focal = OUTSIDE, point, arrows, lines } = scenes[name];
    const buffers = drawStage(WIDTH, HEIGHT, shown, from, focal);
    const over = { viewpoint: from, focal, width: WIDTH, height: HEIGHT };
    const dot = onScreen(point, from, focal, WIDTH, HEIGHT);

    return (
        <>
            <div {...props}>
                <Screen width={WIDTH} height={HEIGHT} label={`The scene in ${name.toLowerCase()} space`} paint={(context) => paintPixels(context, buffers)} className="border-t">
                    {lines && <SpaceLines lines={lines} color="#a9a7ff" {...over} />}
                    {arrows && <SpaceArrows arrows={arrows} {...over} />}
                    {dot && (
                        <svg viewBox={`0 0 ${WIDTH} ${HEIGHT}`} className="pointer-events-none absolute inset-0 size-full">
                            <circle cx={dot.x} cy={dot.y} r={5.5} fill="#ffffff" stroke="#17181d" strokeWidth={2.5} />
                        </svg>
                    )}
                </Screen>
            </div>
            <ol className="border-t">
                {STEPS.map(({ name, numbers, how }, i) => (
                    <li key={name} className="border-b last:border-b-0">
                        <button
                            type="button"
                            aria-pressed={i === step}
                            onClick={() => setStep(i)}
                            className={cn('grid w-full grid-cols-[4.5rem_1fr] items-baseline gap-x-4 px-5 py-2.5 text-left outline-none hover:bg-muted focus-visible:ring-3 focus-visible:ring-ring/50 focus-visible:ring-inset sm:grid-cols-[4.5rem_15rem_1fr]', i === step && 'bg-muted')}
                        >
                            <span className={cn('text-sm', i === step ? 'font-semibold' : 'text-muted-foreground')}>{name}</span>
                            <span className="font-mono text-sm tabular-nums">{numbers}</span>
                            <span className="text-sm text-muted-foreground max-sm:col-start-2">{how}</span>
                        </button>
                    </li>
                ))}
            </ol>
        </>
    );
}
