import { useState } from 'react';
import { Button } from '@/components/ui/button';
import { Control, Controls } from '../book/control';
import { Handle, Label } from '../book/handle';
import { Grid, place, read, show, times, towards, type Plane } from '../book/plane';
import { M, Readout } from '../book/text';

const PLANE: Plane = { width: 480, height: 312, unit: 88, origin: { x: 240, y: 156 } };
const RADIANS = Math.PI / 180;
export const COS = 'var(--inspect)';
export const SIN = 'var(--light)';

/** The two numbers of a point that goes around a circle. */
export function CircleFigure() {
    const [angle, setAngle] = useState(35);
    const [radius, setRadius] = useState(1);
    const theta = angle * RADIANS;
    const point = times(towards(theta), radius);
    const [zero, foot, at] = [{ x: 0, y: 0 }, { x: point.x, y: 0 }, point].map((to) => place(PLANE, to));
    const arc = place(PLANE, times(towards(theta), 0.3));
    const start = place(PLANE, { x: 0.3, y: 0 });
    const label = place(PLANE, times(towards(theta / 2), 0.45));
    const turn = (to: number) => setAngle(((Math.round(to) % 360) + 360) % 360);

    return (
        <>
            <svg viewBox={`0 0 ${PLANE.width} ${PLANE.height}`} className="block w-full border-t">
                <Grid plane={PLANE} />
                <circle cx={zero.x} cy={zero.y} r={PLANE.unit * radius} fill="none" stroke="var(--foreground)" strokeWidth={2} />
                {angle > 2 && <path d={`M${start.x} ${start.y} A${0.3 * PLANE.unit} ${0.3 * PLANE.unit} 0 ${angle > 180 ? 1 : 0} 0 ${arc.x} ${arc.y}`} fill="none" stroke="var(--foreground)" strokeWidth={1.5} />}
                {angle > 12 && <Label at={label}>θ</Label>}
                <line x1={zero.x} y1={zero.y} x2={at.x} y2={at.y} stroke="var(--foreground)" strokeWidth={2} />
                <line x1={zero.x} y1={zero.y} x2={foot.x} y2={foot.y} stroke={COS} strokeWidth={6} strokeLinecap="round" />
                <line x1={foot.x} y1={foot.y} x2={at.x} y2={at.y} stroke={SIN} strokeWidth={6} strokeLinecap="round" />
                {Math.abs(point.x) > 0.25 && (
                    <Label at={{ x: (zero.x + foot.x) / 2, y: zero.y + (point.y >= 0 ? 26 : -18) }} color={COS}>
                        cos θ
                    </Label>
                )}
                {Math.abs(point.y) > 0.15 && (
                    <Label at={{ x: foot.x + (point.x >= 0 ? 26 : -26), y: (foot.y + at.y) / 2 }} color={SIN}>
                        sin θ
                    </Label>
                )}
                <Handle
                    label="Point of the circle"
                    text={`${angle} degrees`}
                    value={angle}
                    min={0}
                    max={360}
                    at={at}
                    color="var(--foreground)"
                    onDrag={(to) => {
                        const { x, y } = read(PLANE, to);
                        turn(Math.atan2(y, x) / RADIANS);
                    }}
                    onStep={(direction) => turn(angle + direction * 3)}
                />
            </svg>
            <Controls>
                <div className="flex flex-wrap gap-2">
                    {[0, 30, 45, 60, 90, 180].map((to) => (
                        <Button key={to} variant="outline" onClick={() => setAngle(to)}>
                            {to}°
                        </Button>
                    ))}
                </div>
                <Control name="Radius" label="Radius" value={radius} text={show(radius, 2)} min={0.5} max={1.5} step={0.05} onChange={setRadius} />
            </Controls>
            <Readout
                items={[
                    { label: <M>{'\\cos\\theta'}</M>, value: <span style={{ color: COS }}>{show(Math.cos(theta), 2)}</span>, note: radius === 1 ? 'To the right' : `× ${show(radius, 2)} = ${show(point.x, 2)} to the right` },
                    { label: <M>{'\\sin\\theta'}</M>, value: <span style={{ color: SIN }}>{show(Math.sin(theta), 2)}</span>, note: radius === 1 ? 'Up' : `× ${show(radius, 2)} = ${show(point.y, 2)} up` },
                    { label: <M>{'\\cos^2\\theta + \\sin^2\\theta'}</M>, value: '1.00', note: `${show(Math.cos(theta) ** 2, 2)} + ${show(Math.sin(theta) ** 2, 2)}, always` }
                ]}
            />
        </>
    );
}
