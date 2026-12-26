import { useState } from 'react';
import { Control, Controls } from '../book/control';
import { clamp, show } from '../book/plane';
import { Readout } from '../book/text';
import { Screen } from '../car/screen';

const [WIDTH, HEIGHT] = [44, 24];
/** How many pixels there are from one stripe to the next. */
const PERIOD = 15;
const SLOPE = 0.42;
const [ORANGE, NAVY] = [
    [255, 115, 31],
    [26, 41, 158]
];

/** Some stripes seen so close that their pixels can be counted. */
export function EdgeFigure() {
    const [width, setWidth] = useState(0);
    // From 0 to 1 across the edge, which is as wide as it says
    const colorAt = (x: number, y: number) => {
        const across = (x + y * SLOPE) / PERIOD;
        const far = (0.25 - Math.abs(across - Math.floor(across) - 0.5)) * PERIOD;
        const t = width ? clamp(far / width + 0.5, 0, 1) : Number(far >= 0);
        const mix = t * t * (3 - 2 * t);
        return `rgb(${ORANGE.map((value, i) => Math.round(value + (NAVY[i] - value) * mix)).join(' ')})`;
    };
    return (
        <>
            <Screen
                width={WIDTH}
                height={HEIGHT}
                label="The edges of some slanted stripes, pixel by pixel"
                paint={(context) => {
                    for (let x = 0; x < WIDTH; x++) {
                        for (let y = 0; y < HEIGHT; y++) {
                            context.fillStyle = colorAt(x + 0.5, y + 0.5);
                            context.fillRect(x, y, 1, 1);
                        }
                    }
                }}
            />
            <Controls>
                <Control name="Width of the edge" label="Width of the edge, in pixels" value={width} text={`${show(width, 1)} px`} min={0} max={6} step={0.5} onChange={setWidth} />
            </Controls>
            <Readout
                items={[
                    { label: 'It is like', value: <span className="text-sm">{width ? 'smoothstep' : 'step'}</span> },
                    { label: 'What you see', value: <span className="font-sans text-sm font-normal">{!width ? 'Each pixel is one color or the other. A staircase' : width <= 2.5 ? 'A pixel or two in between. From afar, a clean line' : 'Too many pixels in between. It looks out of focus'}</span> }
                ]}
            />
        </>
    );
}
