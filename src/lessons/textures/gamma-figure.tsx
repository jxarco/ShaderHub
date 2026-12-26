import { useState } from 'react';
import { Button } from '@/components/ui/button';
import { Control, Controls } from '../book/control';
import { show } from '../book/plane';
import { Readout } from '../book/text';
import type { Vec3 } from '../car/raster';
import { Screen } from '../car/screen';
import { shadePixels } from './picture';

/** The curve of sRGB, in both directions. */
const toLight = (value: number) => (value <= 0.04045 ? value / 12.92 : ((value + 0.055) / 1.055) ** 2.4);
const toStored = (light: number) => (light <= 0.0031308 ? light * 12.92 : 1.055 * light ** (1 / 2.4) - 0.055);

const [RED, GREEN]: Vec3[] = [
    [0.95, 0.1, 0.1],
    [0.1, 0.8, 0.2]
];
const mix = (a: Vec3, b: Vec3, t: number) => a.map((value, i) => value + (b[i] - value) * t) as Vec3;
const inLight = (a: Vec3, b: Vec3, t: number) => mix(a.map(toLight) as Vec3, b.map(toLight) as Vec3, t).map(toStored) as Vec3;

/** The same amount of light, as thin lines and as a flat gray. And what it does to a gradient. */
export function GammaFigure() {
    const [value, setValue] = useState(128);
    const light = toLight(value / 255);
    return (
        <>
            <div className="relative h-52 border-t" style={{ backgroundImage: 'repeating-linear-gradient(0deg, #000 0 1px, #fff 1px 2px)' }} role="img" aria-label="Black and white lines, with a gray square in the middle">
                <div className="absolute inset-y-10 left-1/2 w-1/2 -translate-x-1/2" style={{ backgroundColor: `rgb(${value} ${value} ${value})` }} />
            </div>
            <Controls>
                <Control name="Gray" label="Gray" value={value} text={String(value)} min={0} max={255} step={1} onChange={setValue} />
                <Button variant="outline" onClick={() => setValue(128)}>
                    128
                </Button>
                <Button variant="outline" onClick={() => setValue(188)}>
                    188
                </Button>
            </Controls>
            <div className="grid gap-4 border-t px-5 py-4 sm:grid-cols-2">
                {[
                    { name: 'Mixing the numbers', way: mix },
                    { name: 'Mixing the light', way: inLight }
                ].map(({ name, way }) => (
                    <div key={name}>
                        <Screen width={256} height={40} label={`From red to green, ${name.toLowerCase()}`} className="overflow-hidden rounded-md" paint={(context) => shadePixels(context, (t) => way(RED, GREEN, t))} />
                        <p className="mt-2 text-sm text-muted-foreground">{name}</p>
                    </div>
                ))}
            </div>
            <Readout
                items={[
                    { label: 'What the file says', value: `${value} of 255`, note: `${show(value / 255, 2)} for a shader` },
                    { label: 'The light it gives', value: `${show(light * 100, 0)}%`, note: 'Of the light of white' },
                    { label: 'The lines around it', value: '50%', note: 'Half of them give all, and half nothing' }
                ]}
            />
        </>
    );
}
