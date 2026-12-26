import { useState } from 'react';
import { Choice } from '../book/choice';
import { Controls } from '../book/control';
import { A, B, C, Handle, Label } from '../book/handle';
import { clamp, Grid, Grip, pair, place, PlaneArrow, read, show, type Plane, type Vec2 } from '../book/plane';
import { M, Readout } from '../book/text';
import { FlatCar } from '../car/flat-car';
import { flatApply, flatTurn, Placed, STILL, type Flat } from '../space/flat';

const PLANE: Plane = { width: 480, height: 300, unit: 40, origin: { x: 200, y: 176 } };
/** The front left corner, which is the point to follow. */
const POINT: Vec2 = { x: 2, y: 0.7 };
const RADIANS = Math.PI / 180;

type Way = 'move' | 'turn' | 'scale';

/** The three ways to place something, one at a time. */
export function ThreeFigure() {
    const [way, setWay] = useState<Way>('move');
    const [move, setMove] = useState<Vec2>({ x: 2, y: 1.5 });
    const [angle, setAngle] = useState(35);
    const [size, setSize] = useState<Vec2>({ x: 1.5, y: 1.5 });
    const by: Flat = { move: { ...STILL, move }, turn: flatTurn(angle * RADIANS), scale: { ...STILL, right: { x: size.x, y: 0 }, up: { x: 0, y: size.y } } }[way];
    const point = flatApply(by, POINT);
    const [before, after] = [place(PLANE, POINT), place(PLANE, point)];
    const [c, s] = [Math.cos(angle * RADIANS), Math.sin(angle * RADIANS)];
    const { x, y } = POINT;

    const formulas: Record<Way, { formula: string; right: string; up: string }> = {
        move: { formula: "x' = x + t_x \\qquad y' = y + t_y", right: `${show(x)} + ${show(move.x)}`, up: `${show(y)} + ${show(move.y)}` },
        turn: { formula: "x' = x\\cos\\theta - y\\sin\\theta \\qquad y' = x\\sin\\theta + y\\cos\\theta", right: `${show(x)} × ${show(c, 2)} - ${show(y)} × ${show(s, 2)}`, up: `${show(x)} × ${show(s, 2)} + ${show(y)} × ${show(c, 2)}` },
        scale: { formula: "x' = s_x\\,x \\qquad y' = s_y\\,y", right: `${show(size.x)} × ${show(x)}`, up: `${show(size.y)} × ${show(y)}` }
    };
    const { formula, right, up } = formulas[way];

    return (
        <>
            <svg viewBox={`0 0 ${PLANE.width} ${PLANE.height}`} className="block w-full border-t">
                <Grid plane={PLANE} />
                <Placed plane={PLANE} by={STILL} opacity={0.25}>
                    <FlatCar side="above" x={0} y={0} scale={1} />
                </Placed>
                <Placed plane={PLANE} by={by}>
                    <FlatCar side="above" x={0} y={0} scale={1} />
                </Placed>
                {way === 'turn' && <circle cx={PLANE.origin.x} cy={PLANE.origin.y} r={Math.hypot(x, y) * PLANE.unit} fill="none" stroke="var(--muted-foreground)" strokeDasharray="3 5" />}
                {way === 'scale' && <line x1={PLANE.origin.x} y1={PLANE.origin.y} x2={after.x} y2={after.y} stroke="var(--muted-foreground)" strokeDasharray="3 5" />}
                {way === 'move' && <PlaneArrow plane={PLANE} from={POINT} to={point} color={C} />}
                <circle cx={before.x} cy={before.y} r={5} fill="var(--card)" stroke={A} strokeWidth={2.5} />
                {way !== 'scale' && <circle cx={after.x} cy={after.y} r={6} fill={A} stroke="var(--card)" strokeWidth={2} />}
                {way !== 'scale' && (
                    <Label at={{ x: after.x, y: after.y - 17 }} color={A}>
                        P′
                    </Label>
                )}
                {way === 'move' && <Grip plane={PLANE} label="Move the car" at={move} color={C} min={{ x: -3, y: -2 }} max={{ x: 4, y: 3 }} onMove={setMove} />}
                {way === 'turn' && (
                    <Handle
                        label="Turn the car"
                        text={`${angle} degrees`}
                        value={angle}
                        min={-180}
                        max={180}
                        at={place(PLANE, { x: 2.9 * c, y: 2.9 * s })}
                        color={B}
                        onDrag={(to) => {
                            const at = read(PLANE, to);
                            setAngle(Math.round(Math.atan2(at.y, at.x) / RADIANS));
                        }}
                        onStep={(direction) => setAngle(angle + direction * 5)}
                    />
                )}
                {way === 'scale' && <Grip plane={PLANE} label="Stretch the car from its corner" at={point} color={A} snap={0.1} min={{ x: -4, y: -2.6 }} max={{ x: 6, y: 3.6 }} onMove={(to) => setSize({ x: clamp(to.x / x, -2, 3), y: clamp(to.y / y, -3.7, 5) })} />}
            </svg>
            <Controls>
                <Choice
                    label="Transformation"
                    options={[
                        { value: 'move', name: 'Move' },
                        { value: 'turn', name: 'Turn' },
                        { value: 'scale', name: 'Scale' }
                    ]}
                    value={way}
                    onChange={setWay}
                />
                <span className="flex flex-wrap gap-x-6">
                    {formula.split(' \\qquad ').map((part) => (
                        <M key={part}>{part}</M>
                    ))}
                </span>
            </Controls>
            <Readout
                items={[
                    { label: 'The corner, before', value: pair(POINT) },
                    { label: 'The corner, after', value: <span style={{ color: A }}>{pair(point)}</span> },
                    { label: 'How', value: <span className="block text-sm">{right}</span>, note: <span className="block font-mono text-sm text-foreground">{up}</span> }
                ]}
            />
        </>
    );
}
