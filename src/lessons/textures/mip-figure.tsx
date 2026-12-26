import { useMemo, useState } from 'react';
import { Choice } from '../book/choice';
import { PlayButton, useClock } from '../book/clock';
import { Controls } from '../book/control';
import { Handle } from '../book/handle';
import { clamp, show } from '../book/plane';
import { Readout } from '../book/text';
import type { Vec3 } from '../car/raster';
import { Screen } from '../car/screen';
import { bilinear, mipmaps, nearest, shadePixels, type Picture } from './picture';

const [WIDTH, HEIGHT] = [320, 180];
const SIZE = 64;
const EYE = 1;
const FOCAL = 1.3;
const HORIZON = 0.72;
const ASPECT = WIDTH / HEIGHT;
/** How far a tile of the floor goes, in meters. */
const TILE = 1.6;

/** Tiles with a thin joint, which is the first thing to break. */
const TILES: Picture = {
    width: SIZE,
    height: SIZE,
    at: (column, row) => {
        const half = SIZE / 2;
        if (column % half < 2 || row % half < 2) return [0.93, 0.9, 0.84];
        return column < half === row < half ? [0.78, 0.33, 0.16] : [0.16, 0.22, 0.42];
    }
};
/** One color for each level, to see which one is used. */
const LEVELS: Vec3[] = [
    [0.85, 0.3, 0.3],
    [0.9, 0.55, 0.2],
    [0.9, 0.8, 0.25],
    [0.35, 0.7, 0.35],
    [0.25, 0.65, 0.75],
    [0.35, 0.4, 0.85],
    [0.65, 0.35, 0.8]
];

type Mode = 'one' | 'mipmaps' | 'levels';

/** A floor that goes away, with one image or with a smaller one for each distance. */
export function MipFigure() {
    const clock = useClock();
    const levels = useMemo(() => mipmaps(TILES), []);
    const [mode, setMode] = useState<Mode>('one');
    const [row, setRow] = useState(0.55);

    /** How far the floor is at a height of the picture, and how many texels fit in one of its pixels. */
    const floorAt = (y: number) => {
        const down = (HORIZON - y) * 2;
        const distance = (EYE * FOCAL) / down;
        const wide = distance / FOCAL;
        // Slanted, it covers more of the floor along than across
        const long = (distance * distance) / (EYE * FOCAL);
        const texels = ((2 / HEIGHT) * Math.max(wide, long) * SIZE) / TILE;
        return { distance, texels, level: clamp(Math.log2(Math.max(texels, 1)), 0, levels.length - 1) };
    };
    const color = (x: number, y: number): Vec3 => {
        if (y >= HORIZON - 0.004) return [0.55 + 0.2 * y, 0.7 + 0.1 * y, 0.86];
        const { distance, level } = floorAt(y);
        const u = (((x - 0.5) * 2 * ASPECT * distance) / FOCAL) / TILE;
        const v = (distance + clock.time * 0.8) / TILE;
        if (mode === 'one') return nearest(TILES, u, v, 'repeat');
        const [low, t] = [Math.floor(level), level % 1];
        const [a, b] = [low, Math.min(low + 1, levels.length - 1)].map((i): Vec3 => (mode === 'levels' ? LEVELS[i] : bilinear(levels[i], u, v, 'repeat')));
        const mixed = a.map((value, i) => value + (b[i] - value) * t) as Vec3;
        if (mode === 'mipmaps') return mixed;
        const [light] = bilinear(levels[low], u, v, 'repeat');
        return mixed.map((value) => value * (0.55 + 0.5 * light)) as Vec3;
    };
    const { distance, texels, level } = floorAt(row);
    const used = Math.round(level);
    const move = (to: number) => setRow(clamp(to, 0.03, HORIZON - 0.02));

    return (
        <>
            <div ref={clock.watch}>
                <Screen width={WIDTH} height={HEIGHT} label="A tiled floor that goes to the horizon" paint={(context) => shadePixels(context, color)}>
                    <svg viewBox={`0 0 ${WIDTH} ${HEIGHT}`} className="absolute inset-0 size-full">
                        <line x1={0} x2={WIDTH} y1={(1 - row) * HEIGHT} y2={(1 - row) * HEIGHT} stroke="#ffffff" strokeWidth={0.8} strokeDasharray="3 3" />
                        <Handle label="Row of the picture" text={`${show(distance)} meters away`} value={row * 100} min={0} max={Math.round(HORIZON * 100)} at={{ x: WIDTH / 2, y: (1 - row) * HEIGHT }} scale={0.55} color="var(--foreground)" onDrag={({ y }) => move(1 - y / HEIGHT)} onStep={(direction) => move(row + direction * 0.02)} />
                    </svg>
                </Screen>
            </div>
            <div className="flex items-end gap-2 overflow-x-auto border-t px-5 py-4 sm:gap-3">
                {levels.map((picture, i) => (
                    <div key={i} className="shrink-0 text-center">
                        <Screen
                            width={picture.width}
                            height={picture.height}
                            label={`Level ${i}, of ${picture.width} by ${picture.width}`}
                            // Close to their real sizes, but the smallest ones could not be seen
                            className={`mx-auto overflow-hidden rounded-[3px] ${mode !== 'one' && i === used ? 'outline-3 outline-offset-2 outline-inspect' : ''} ${['w-28', 'w-20', 'w-14', 'w-10', 'w-7', 'w-5', 'w-4'][i]}`}
                            paint={(context) => shadePixels(context, (u, v) => (mode === 'levels' ? LEVELS[i] : nearest(picture, u, v)))}
                        />
                        <p className="mt-2 font-mono text-xs text-muted-foreground">{picture.width}</p>
                    </div>
                ))}
            </div>
            <Controls>
                <Choice
                    label="How to read it"
                    options={[
                        { value: 'one', name: 'Only the big one' },
                        { value: 'mipmaps', name: 'Mipmaps' },
                        { value: 'levels', name: 'Show the levels' }
                    ]}
                    value={mode}
                    onChange={setMode}
                />
                <PlayButton clock={clock} />
            </Controls>
            <Readout
                items={[
                    { label: 'How far this row is', value: `${show(distance)} m` },
                    { label: 'Texels in one of its pixels', value: `${show(texels, texels < 10 ? 1 : 0)}`, note: 'From one side to the other' },
                    { label: 'Level', value: show(level), note: mode === 'one' ? 'It is not used' : `Between ${levels[Math.floor(level)].width} and ${levels[Math.min(levels.length - 1, Math.ceil(level))].width} texels` }
                ]}
            />
        </>
    );
}
