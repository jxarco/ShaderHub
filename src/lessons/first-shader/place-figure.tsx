import { useState } from 'react';
import { Controls } from '../book/control';
import { A, B, Handle, Label } from '../book/handle';
import { OnOff } from '../book/on-off';
import { clamp, show } from '../book/plane';
import { Readout } from '../book/text';

/** The bottom left corner of the picture in the drawing. */
const CORNER = { x: 56, y: 262 };
/** How many pixels each unit of the drawing is. */
const PIXELS = 4;
const LIMITS = { width: [120, 390], height: [70, 216] };

/** The same place, in pixels and from 0 to 1, in a picture that can change its size. */
export function PlaceFigure() {
    const [size, setSize] = useState({ width: 330, height: 190 });
    const [uv, setUv] = useState({ x: 0.7, y: 0.6 });
    const [pixels, setPixels] = useState(false);
    const { width, height } = size;
    const at = { x: CORNER.x + uv.x * width, y: CORNER.y - uv.y * height };
    const resolution = { x: width * PIXELS, y: height * PIXELS };
    const coord = { x: uv.x * resolution.x, y: uv.y * resolution.y };

    const resize = (to: { width: number; height: number }) => {
        const next = { width: Math.round(clamp(to.width, LIMITS.width[0], LIMITS.width[1])), height: Math.round(clamp(to.height, LIMITS.height[0], LIMITS.height[1])) };
        // What does not move is one of the two: the part of the picture, or the number of pixels
        if (pixels) setUv({ x: clamp((uv.x * width) / next.width, 0, 1), y: clamp((uv.y * height) / next.height, 0, 1) });
        setSize(next);
    };
    const move = (x: number, y: number) => setUv({ x: clamp(x, 0, 1), y: clamp(y, 0, 1) });

    return (
        <>
            <svg viewBox="0 0 480 300" className="block w-full border-t">
                <defs>
                    <linearGradient id="place-red" x1="0" x2="1" y1="0" y2="0">
                        <stop offset="0" stopColor="#000" />
                        <stop offset="1" stopColor="#f00" />
                    </linearGradient>
                    <linearGradient id="place-green" x1="0" x2="0" y1="1" y2="0">
                        <stop offset="0" stopColor="#000" />
                        <stop offset="1" stopColor="#0f0" />
                    </linearGradient>
                </defs>
                <g style={{ isolation: 'isolate' }}>
                    <rect x={CORNER.x} y={CORNER.y - height} width={width} height={height} fill="url(#place-red)" />
                    <rect x={CORNER.x} y={CORNER.y - height} width={width} height={height} fill="url(#place-green)" style={{ mixBlendMode: 'screen' }} />
                </g>
                <line x1={CORNER.x} y1={at.y} x2={at.x} y2={at.y} stroke="#ffffff" strokeWidth={2} strokeDasharray="5 4" />
                <line x1={at.x} y1={CORNER.y} x2={at.x} y2={at.y} stroke="#ffffff" strokeWidth={2} strokeDasharray="5 4" />
                <Label at={{ x: at.x, y: CORNER.y + 15 }} color={A}>
                    {show(uv.x, 2)}
                </Label>
                <Label at={{ x: CORNER.x - 8, y: at.y }} color={B} anchor="end">
                    {show(uv.y, 2)}
                </Label>
                <Label at={{ x: CORNER.x - 8, y: CORNER.y + 14 }} anchor="end">
                    0, 0
                </Label>
                <Label at={{ x: CORNER.x + width, y: CORNER.y - height - 28 }}>1, 1</Label>
                <Handle label="A pixel" text={`${show(uv.x, 2)}, ${show(uv.y, 2)}`} value={uv.x * 100} min={0} max={100} at={at} color="var(--foreground)" onDrag={({ x, y }) => move((x - CORNER.x) / width, (CORNER.y - y) / height)} onNudge={(right, up) => move(uv.x + right * 0.02, uv.y + up * 0.02)} />
                <Handle
                    label="Corner of the picture"
                    text={`${resolution.x} by ${resolution.y} pixels`}
                    value={width}
                    min={LIMITS.width[0]}
                    max={LIMITS.width[1]}
                    at={{ x: CORNER.x + width, y: CORNER.y - height }}
                    color="var(--view)"
                    onDrag={({ x, y }) => resize({ width: x - CORNER.x, height: CORNER.y - y })}
                    onNudge={(right, up) => resize({ width: width + right * 10, height: height + up * 10 })}
                />
            </svg>
            <Controls>
                <OnOff on={pixels} onChange={setPixels}>
                    Keep the same fragCoord when the size changes
                </OnOff>
            </Controls>
            <Readout
                items={[
                    { label: 'iResolution', value: `(${resolution.x}, ${resolution.y})`, note: 'The size of the picture, in pixels' },
                    { label: 'fragCoord', value: `(${show(coord.x, 0)}, ${show(coord.y, 0)})`, note: 'Pixels from the corner' },
                    {
                        label: 'fragUV',
                        value: (
                            <>
                                (<span style={{ color: A }}>{show(uv.x, 2)}</span>, <span style={{ color: B }}>{show(uv.y, 2)}</span>)
                            </>
                        ),
                        note: `${show(coord.x, 0)} / ${resolution.x}, and ${show(coord.y, 0)} / ${resolution.y}`
                    }
                ]}
            />
        </>
    );
}
