import { useMemo, useState } from 'react';
import { Button } from '@/components/ui/button';
import { Handle } from '../book/handle';
import { clamp, show } from '../book/plane';
import { Readout } from '../book/text';
import { Screen } from '../car/screen';
import { carPicture, nearest, shadePixels } from './picture';

interface Uv {
    u: number;
    v: number;
}

const [WIDTH, HEIGHT] = [160, 120];
const NAMES = ['A', 'B', 'C', 'D'];
const COLORS = ['var(--inspect)', 'var(--light)', 'var(--view)', 'var(--foreground)'];
/** On the dark pictures, which are the same in both themes. */
const ON_DARK = ['#a9a7ff', '#ffb454', '#7cc7e8', '#ffffff'];
/** Bottom left, bottom right, top right and top left, on the poster. */
const CORNERS: Uv[] = [
    { u: 0, v: 0 },
    { u: 1, v: 0 },
    { u: 1, v: 1 },
    { u: 0, v: 1 }
];
const PRESETS: { name: string; uvs: Uv[] }[] = [
    { name: 'All of it', uvs: CORNERS },
    { name: 'Only a part', uvs: [{ u: 0.5, v: 0.2 }, { u: 0.95, v: 0.2 }, { u: 0.95, v: 0.65 }, { u: 0.5, v: 0.65 }] },
    { name: 'Mirrored', uvs: [CORNERS[1], CORNERS[0], CORNERS[3], CORNERS[2]] },
    { name: 'On its side', uvs: [CORNERS[1], CORNERS[2], CORNERS[3], CORNERS[0]] }
];

/** The corners of the poster say where to look in the image, and everything in between is interpolated. */
export function MappingFigure() {
    const [uvs, setUvs] = useState(CORNERS);
    const picture = useMemo(() => carPicture(WIDTH, HEIGHT), []);
    const move = (corner: number, u: number, v: number) => setUvs(uvs.map((uv, i) => (i === corner ? { u: clamp(u, 0, 1), v: clamp(v, 0, 1) } : uv)));

    /** The poster is made of two triangles: A B C and A C D. */
    const lookAt = (x: number, y: number) => {
        const [a, b, c, d] = uvs;
        const mix = (key: 'u' | 'v') => (y <= x ? a[key] + (b[key] - a[key]) * x + (c[key] - b[key]) * y : a[key] + (c[key] - d[key]) * x + (d[key] - a[key]) * y);
        return nearest(picture, mix('u'), mix('v'));
    };
    const at = ({ u, v }: Uv) => ({ x: u * 320, y: (1 - v) * 240 });

    return (
        <>
            <div className="grid gap-px border-t bg-border sm:grid-cols-2">
                <div className="bg-card px-5 pt-3 pb-5">
                    <p className="mb-3 text-sm text-muted-foreground">The image, with the UVs of each corner</p>
                    <Screen width={WIDTH} height={HEIGHT} label="The image to read from" paint={(context) => shadePixels(context, (u, v) => nearest(picture, u, v))}>
                        <svg viewBox="0 0 320 240" className="absolute inset-0 size-full overflow-visible">
                            <polygon points={uvs.map((uv) => `${at(uv).x},${at(uv).y}`).join(' ')} fill="none" stroke="#ffffff" strokeWidth={2.5} strokeLinejoin="round" />
                            <line x1={at(uvs[0]).x} y1={at(uvs[0]).y} x2={at(uvs[2]).x} y2={at(uvs[2]).y} stroke="#ffffff" strokeWidth={1.5} strokeDasharray="4 4" opacity={0.8} />
                            {uvs.map((uv, i) => (
                                <Handle key={i} label={`Corner ${NAMES[i]}`} text={`u ${show(uv.u, 2)}, v ${show(uv.v, 2)}`} value={uv.u * 100} min={0} max={100} at={at(uv)} color={COLORS[i]} onDrag={({ x, y }) => move(i, x / 320, 1 - y / 240)} onNudge={(right, up) => move(i, uv.u + right * 0.02, uv.v + up * 0.02)} />
                            ))}
                        </svg>
                    </Screen>
                </div>
                <div className="bg-card px-5 pt-3 pb-5">
                    <p className="mb-3 text-sm text-muted-foreground">What is painted on the poster</p>
                    <Screen width={WIDTH} height={HEIGHT} label="The poster, with what each point of it reads" paint={(context) => shadePixels(context, lookAt)}>
                        <svg viewBox="0 0 320 240" className="pointer-events-none absolute inset-0 size-full overflow-visible">
                            {CORNERS.map((corner, i) => (
                                <g key={i} transform={`translate(${at(corner).x + (corner.u ? -16 : 16)} ${at(corner).y + (corner.v ? 16 : -16)})`}>
                                    <circle r={11} fill="#17181d" opacity={0.85} />
                                    <text textAnchor="middle" dominantBaseline="central" className="text-[13px] font-semibold select-none" fill={ON_DARK[i]}>
                                        {NAMES[i]}
                                    </text>
                                </g>
                            ))}
                        </svg>
                    </Screen>
                </div>
            </div>
            <div className="flex flex-wrap gap-2 border-t px-5 py-3.5">
                {PRESETS.map(({ name, uvs }) => (
                    <Button key={name} variant="outline" onClick={() => setUvs(uvs)}>
                        {name}
                    </Button>
                ))}
            </div>
            <Readout items={uvs.map(({ u, v }, i) => ({ label: `UV of corner ${NAMES[i]}`, value: <span style={{ color: COLORS[i] }}>{`(${show(u, 2)}, ${show(v, 2)})`}</span> }))} />
        </>
    );
}
