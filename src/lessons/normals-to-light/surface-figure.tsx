import { useState } from 'react';
import { Slider } from '@/components/ui/slider';
import { Arrow, Handle, Label, NORMAL, type Point } from '../book/handle';
import { M, Readout } from '../book/text';

const CENTER = { x: 200, y: 142 };
const RADIUS = 84;
const ARROW = 46;
const TAU = Math.PI * 2;

const along = (from: Point, angle: number, distance: number): Point => ({ x: from.x + Math.cos(angle) * distance, y: from.y - Math.sin(angle) * distance });
const between = (a: Point, b: Point, t: number): Point => ({ x: a.x + (b.x - a.x) * t, y: a.y + (b.y - a.y) * t });
const number = (value: number) => (Math.abs(value) < 0.005 ? 0 : value).toFixed(2);

/** A slice of a ball made of flat pieces, and the normal that a pixel gets between two vertices. */
export function SurfaceFigure() {
    const [sides, setSides] = useState(7);
    const [angle, setAngle] = useState(1.02);

    const piece = TAU / sides;
    const first = Math.floor(angle / piece);
    const inside = angle - first * piece;
    const [a, b] = [first * piece, (first + 1) * piece];
    // Where the line from the center crosses the flat piece
    const t = Math.sin(inside) / (Math.sin(inside) + Math.sin(piece - inside));
    const at = between(along(CENTER, a, RADIUS), along(CENTER, b, RADIUS), t);
    const normal = between({ x: Math.cos(a), y: Math.sin(a) }, { x: Math.cos(b), y: Math.sin(b) }, t);
    const length = Math.hypot(normal.x, normal.y);
    const vertices = Array.from({ length: sides }, (_, i) => i * piece);

    return (
        <>
            <svg viewBox="0 0 400 284" className="mx-auto block w-full max-w-[540px]">
                <circle cx={CENTER.x} cy={CENTER.y} r={RADIUS} fill="none" stroke="var(--border)" strokeDasharray="3 5" />
                <polygon points={vertices.map((angle) => along(CENTER, angle, RADIUS)).map(({ x, y }) => `${x},${y}`).join(' ')} fill="var(--secondary)" stroke="var(--foreground)" strokeWidth={2} strokeLinejoin="round" />
                {vertices.map((angle) => (
                    <Arrow key={angle} from={along(CENTER, angle, RADIUS)} to={along(CENTER, angle, RADIUS + ARROW * 0.6)} color="color-mix(in srgb, var(--inspect) 45%, transparent)" width={2} />
                ))}
                <Arrow from={at} to={along(at, (a + b) / 2, ARROW)} color="var(--muted-foreground)" width={2} />
                <Arrow from={at} to={{ x: at.x + normal.x * ARROW, y: at.y - normal.y * ARROW }} color={NORMAL} width={3.5} />
                <Label at={{ x: at.x + (normal.x / length) * (ARROW + 12), y: at.y - (normal.y / length) * (ARROW + 12) }} color={NORMAL}>
                    N
                </Label>
                <Handle
                    label="Point of the surface"
                    text={`${Math.round((angle * 360) / TAU)} degrees around the ball`}
                    value={(angle * 360) / TAU}
                    min={0}
                    max={360}
                    at={at}
                    color="var(--foreground)"
                    onDrag={({ x, y }) => setAngle((Math.atan2(CENTER.y - y, x - CENTER.x) + TAU) % TAU)}
                    onStep={(direction) => setAngle((angle + direction * 0.06 + TAU) % TAU)}
                />
            </svg>
            <div className="flex items-center gap-4 px-5 pb-4 text-sm">
                <span className="w-20 shrink-0">Flat pieces</span>
                <Slider aria-label="Flat pieces" className="max-w-64" min={4} max={40} step={1} value={[sides]} onValueChange={([next]) => setSides(next)} />
                <span className="w-6 font-mono tabular-nums">{sides}</span>
            </div>
            <Readout
                items={[
                    { label: <>Interpolated <M>{'\\N'}</M></>, value: `${number(normal.x)}, ${number(normal.y)}` },
                    { label: <>Its length, <M>{'\\lvert \\N \\rvert'}</M></>, value: length.toFixed(3), note: length < 0.995 ? 'Too short' : 'Almost 1' },
                    { label: 'After normalize', value: `${number(normal.x / length)}, ${number(normal.y / length)}`, note: 'Length 1' }
                ]}
            />
        </>
    );
}
