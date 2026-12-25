import { useMemo, useState } from 'react';
import { Slider } from '@/components/ui/slider';
import type { Project, Uniform } from '@/format/project';
import { createPass, MESH_VERTEX } from '@/format/templates';
import { fromHex, toHex } from '@/lib/color';
import { useBook } from '../book/context';
import { Handle, LIGHT, type Point } from '../book/handle';
import { LiveFigure } from '../book/live-figure';
import { M, Readout } from '../book/text';
import { SUN } from './code';

/** How big the ball is in a square canvas, where the canvas goes from -100 to 100. */
const BALL = 61.7;
const LIMIT = 92;

/** In front of the ball the sun is in front of it, and past its edge it starts to go behind. */
function directionOf({ x, y }: Point): [number, number, number] {
    const distance = Math.hypot(x, y);
    const angle = (distance / BALL) * (Math.PI / 2);
    const across = distance ? Math.sin(angle) / distance : 0;
    return [x * across, -y * across, Math.cos(angle)];
}

export function SunFigure() {
    const { language } = useBook();
    const [sun, setSun] = useState<Point>({ x: 38, y: -40 });
    const [ambient, setAmbient] = useState(0.08);
    const [albedo, setAlbedo] = useState([1, 0.45, 0.12]);
    const direction = directionOf(sun);

    const base = useMemo(() => createPass('mesh', 'Mesh', language, { code: { wgsl: MESH_VERTEX.wgsl + SUN.wgsl, glsl: MESH_VERTEX.glsl + SUN.glsl }, model: 'sphere' }), [language]);
    const project = useMemo((): Project => {
        const range = { min: 0, max: 1 };
        const uniforms: Uniform[] = [
            { name: 'sun', type: 'vec3', value: directionOf(sun), ...range },
            { name: 'ambient', type: 'float', value: [ambient], ...range },
            { name: 'albedo', type: 'color', value: albedo, ...range }
        ];
        return { version: 2, id: 'sun', name: 'A ball and a sun', language, passes: [{ ...base, uniforms }], updatedAt: 0 };
    }, [base, language, sun, ambient, albedo]);

    const move = ({ x, y }: Point) => {
        const distance = Math.hypot(x, y);
        const scale = distance > LIMIT ? LIMIT / distance : 1;
        setSun({ x: x * scale, y: y * scale });
    };
    /** The keyboard takes it around the ball. */
    const turn = (step: number) => move({ x: sun.x * Math.cos(step * 0.12) - sun.y * Math.sin(step * 0.12), y: sun.x * Math.sin(step * 0.12) + sun.y * Math.cos(step * 0.12) });

    return (
        <>
            <div className="grid sm:grid-cols-[minmax(0,3fr)_minmax(0,2fr)]">
                <LiveFigure project={project} label="A matte ball with a light that can be moved" className="aspect-square">
                    <svg viewBox="-100 -100 200 200" className="pointer-events-none absolute inset-0 size-full">
                        <line x1={sun.x} y1={sun.y} x2={sun.x * 0.25} y2={sun.y * 0.25} stroke="#ffb454" strokeWidth={0.8} strokeDasharray="2 2.5" opacity={direction[2] < 0 ? 0.35 : 0.9} />
                        <g className="pointer-events-auto">
                            <Handle label="The light" text={direction[2] < 0 ? 'Behind the ball' : 'In front of the ball'} value={(Math.atan2(-sun.y, sun.x) * 180) / Math.PI} min={-180} max={180} at={sun} scale={0.65} color="#ffb454" onDrag={move} onStep={turn} />
                        </g>
                    </svg>
                </LiveFigure>
                <div className="flex flex-col justify-center gap-6 px-5 py-6 text-sm max-sm:border-t sm:border-l">
                    <div className="text-base">
                        <M>{'\\begin{aligned}&\\text{albedo}\\, \\times \\\\ &\\big(\\text{ambient} + \\max(\\N \\cdot \\L, 0)\\big)\\end{aligned}'}</M>
                    </div>
                    <div className="grid gap-2">
                        <span className="flex justify-between">
                            Ambient <span className="font-mono tabular-nums">{ambient.toFixed(2)}</span>
                        </span>
                        <Slider aria-label="Ambient" min={0} max={1} step={0.01} value={[ambient]} onValueChange={([next]) => setAmbient(next)} />
                    </div>
                    <label className="flex items-center justify-between gap-3">
                        Albedo
                        <input type="color" value={toHex(albedo)} onChange={(event) => setAlbedo(fromHex(event.target.value))} className="h-8 w-16 cursor-pointer rounded-md border bg-transparent p-1" />
                    </label>
                </div>
            </div>
            <Readout
                items={['to the right', 'up', 'towards you'].map((place, i) => ({ label: <><M>{`\\L_${'xyz'[i]}`}</M>, {place}</>, value: <span style={{ color: LIGHT }}>{(Math.abs(direction[i]) < 0.005 ? 0 : direction[i]).toFixed(2)}</span> }))}
            />
        </>
    );
}
