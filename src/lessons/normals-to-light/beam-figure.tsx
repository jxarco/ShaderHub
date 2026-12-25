import { useState } from 'react';
import { Arrow, Handle, Label, LIGHT, NORMAL } from '../book/handle';
import { M, Readout } from '../book/text';

const CENTER = { x: 200, y: 214 };
const FAR = 162;
/** Half of the width of the beam, which is always the same. */
const HALF = 26;
const LIMIT = 80;

const radians = (degrees: number) => (degrees * Math.PI) / 180;

/** The same beam of light on a surface that it meets at different angles. */
export function BeamFigure() {
    const [angle, setAngle] = useState(48);
    const [sin, cos] = [Math.sin(radians(angle)), Math.cos(radians(angle))];
    const sun = { x: CENTER.x + sin * FAR, y: CENTER.y - cos * FAR };
    const spread = HALF / cos;
    const corners = [
        [CENTER.x - spread, CENTER.y],
        [CENTER.x + spread, CENTER.y],
        [sun.x + cos * HALF, sun.y + sin * HALF],
        [sun.x - cos * HALF, sun.y - sin * HALF]
    ];
    const turn = (degrees: number) => setAngle(Math.min(LIMIT, Math.max(-LIMIT, Math.round(degrees))));
    const arc = { x: CENTER.x + sin * 42, y: CENTER.y - cos * 42 };

    return (
        <>
            <svg viewBox="0 24 400 238" className="mx-auto block w-full max-w-[540px]">
                <polygon points={corners.map((corner) => corner.join()).join(' ')} fill={LIGHT} opacity={0.22} />
                {[-1, -0.33, 0.33, 1].map((i) => (
                    <line key={i} x1={sun.x + cos * HALF * i} y1={sun.y + sin * HALF * i} x2={CENTER.x + spread * i} y2={CENTER.y} stroke={LIGHT} strokeWidth={1.5} opacity={0.75} />
                ))}
                {/* What the surface looks like: the same light, on more or less of it */}
                <rect x={20} y={CENTER.y} width={360} height={16} rx={3} fill="#17171a" />
                <rect x={CENTER.x - spread} y={CENTER.y} width={spread * 2} height={16} fill={`rgb(${255 * cos} ${190 * cos} ${95 * cos})`} />
                <line x1={20} y1={CENTER.y} x2={380} y2={CENTER.y} stroke="var(--foreground)" strokeWidth={2} />
                <line x1={CENTER.x - spread} y1={CENTER.y + 26} x2={CENTER.x + spread} y2={CENTER.y + 26} stroke="var(--foreground)" strokeWidth={1.5} />
                <Label at={{ x: CENTER.x, y: CENTER.y + 39 }}>lit area</Label>
                <Arrow from={CENTER} to={{ x: CENTER.x, y: CENTER.y - 84 }} color={NORMAL} width={3.5} />
                <Label at={{ x: CENTER.x, y: CENTER.y - 97 }} color={NORMAL}>
                    N
                </Label>
                {Math.abs(angle) > 3 && <path d={`M${CENTER.x} ${CENTER.y - 42} A42 42 0 0 ${angle > 0 ? 1 : 0} ${arc.x} ${arc.y}`} fill="none" stroke="var(--foreground)" strokeWidth={1.5} />}
                {Math.abs(angle) > 14 && <Label at={{ x: CENTER.x + Math.sin(radians(angle / 2)) * 56, y: CENTER.y - Math.cos(radians(angle / 2)) * 56 }}>θ</Label>}
                <Handle label="Angle of the light" text={`${angle} degrees`} value={angle} min={-LIMIT} max={LIMIT} at={sun} color={LIGHT} onDrag={({ x, y }) => turn((Math.atan2(x - CENTER.x, CENTER.y - y) * 180) / Math.PI)} onStep={(direction) => turn(angle + direction * 3)} />
            </svg>
            <Readout
                items={[
                    { label: <>Angle, <M>{'\\theta'}</M></>, value: `${Math.abs(angle)}°` },
                    { label: <>Lit area, <M>{'1 / \\cos\\theta'}</M></>, value: `${(1 / cos).toFixed(2)} ×` },
                    { label: <>Light for each part of it, <M>{'\\cos\\theta'}</M></>, value: cos.toFixed(2) }
                ]}
            />
        </>
    );
}
