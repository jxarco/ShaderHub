import { useState } from 'react';
import { Control, Controls } from '../book/control';
import { A, C } from '../book/handle';
import { OnOff } from '../book/on-off';
import { add, Grid, Grip, lengthOf, minus, pair, place, PlaneArrow, show, times, type Plane, type Vec2 } from '../book/plane';
import { M, Readout } from '../book/text';
import { Cone, FlatCar } from '../car/flat-car';

const PLANE: Plane = { width: 480, height: 300, unit: 34, origin: { x: 70, y: 226 } };
const START: Vec2 = { x: 0, y: 0 };

/** Moving some meters towards something, with a direction of length 1 or without it. */
export function WalkFigure() {
    const [target, setTarget] = useState<Vec2>({ x: 6, y: 3 });
    const [meters, setMeters] = useState(3);
    const [normalized, setNormalized] = useState(true);
    const difference = minus(target, START);
    const length = lengthOf(difference);
    const unit = times(difference, 1 / length);
    const direction = normalized ? unit : difference;
    const position = add(START, times(direction, meters));
    const moved = lengthOf(times(direction, meters));
    const wrong = Math.abs(moved - meters) > 0.05;
    const [start, end, cone] = [START, position, target].map((point) => place(PLANE, point));
    const gone = end.x > PLANE.width + 30 || end.y < -30;

    return (
        <>
            <svg viewBox={`0 0 ${PLANE.width} ${PLANE.height}`} className="block w-full border-t">
                <Grid plane={PLANE} />
                <circle cx={start.x} cy={start.y} r={PLANE.unit} fill={C} fillOpacity={0.1} stroke={C} strokeWidth={1.5} strokeDasharray="4 4" />
                <PlaneArrow plane={PLANE} to={target} color="color-mix(in srgb, var(--inspect) 45%, transparent)" width={2.5} held />
                <line x1={start.x} y1={start.y} x2={end.x} y2={end.y} stroke={wrong ? 'var(--destructive)' : 'var(--foreground)'} strokeWidth={7} strokeLinecap="round" opacity={0.3} />
                <Cone x={cone.x} y={cone.y} scale={28} />
                <FlatCar side="above" x={end.x} y={end.y} scale={14} angle={Math.atan2(unit.y, unit.x)} />
                <PlaneArrow plane={PLANE} to={direction} color={C} width={4} />
                <Grip plane={PLANE} label="The cone" at={target} color={A} snap={0.5} min={{ x: 0.5, y: -1.5 }} max={{ x: 11.5, y: 6 }} onMove={setTarget} />
            </svg>
            <Controls>
                <Control name="Move" label="Meters to move" value={meters} text={`${show(meters)} m`} min={0} max={8} step={0.1} onChange={setMeters} />
                <OnOff on={normalized} onChange={setNormalized}>
                    Normalize
                </OnOff>
            </Controls>
            <Readout
                items={[
                    { label: normalized ? <>Direction, <M>{'\\va / \\lvert \\va \\rvert'}</M></> : <>Direction, <M>{'\\va'}</M> as it is</>, value: <span style={{ color: C }}>{pair(direction, 2)}</span>, note: `Its length is ${show(lengthOf(direction), 2)}` },
                    { label: 'Where the car gets', value: pair(position), note: gone ? 'It has left the picture' : 'Start + direction × meters' },
                    { label: 'What it has moved', value: <span className={wrong ? 'text-destructive' : undefined}>{show(moved)} m</span>, note: wrong ? `You asked for ${show(meters)} m` : 'What you asked for' }
                ]}
            />
        </>
    );
}
