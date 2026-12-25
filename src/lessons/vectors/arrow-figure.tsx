import { useState } from 'react';
import { Button } from '@/components/ui/button';
import { A, B, C, Label } from '../book/handle';
import { OnOff } from '../book/on-off';
import { Grid, Grip, add, minus, pair, place, PlaneArrow, show, type Plane, type Vec2 } from '../book/plane';
import { M, Readout } from '../book/text';

const PLANE: Plane = { width: 480, height: 300, unit: 34, origin: { x: 206, y: 184 } };
const COPIES: Vec2[] = [
    { x: -5, y: 2 },
    { x: 3, y: -2.5 },
    { x: -4.5, y: -2.5 },
    { x: 3.5, y: 2 }
];

/** An arrow can start anywhere. Its numbers only say how to go from its start to its tip. */
export function ArrowFigure() {
    const [start, setStart] = useState<Vec2>({ x: -4, y: 1 });
    const [tip, setTip] = useState<Vec2>({ x: -1, y: 3 });
    const [copies, setCopies] = useState(false);
    const vector = minus(tip, start);
    const corner = { x: tip.x, y: start.y };
    const [from, turn, to] = [start, corner, tip].map((point) => place(PLANE, point));

    return (
        <>
            <svg viewBox={`0 0 ${PLANE.width} ${PLANE.height}`} className="block w-full border-t">
                <Grid plane={PLANE} />
                {copies && (
                    <g opacity={0.35}>
                        {COPIES.map((copy, i) => (
                            <PlaneArrow key={i} plane={PLANE} from={copy} to={add(copy, vector)} color={A} />
                        ))}
                    </g>
                )}
                <line x1={from.x} y1={from.y} x2={turn.x} y2={turn.y} stroke={B} strokeWidth={2.5} strokeDasharray="5 4" />
                <line x1={turn.x} y1={turn.y} x2={to.x} y2={to.y} stroke={C} strokeWidth={2.5} strokeDasharray="5 4" />
                {Math.abs(vector.x) > 0.8 && (
                    <Label at={{ x: (from.x + turn.x) / 2, y: from.y + (vector.y >= 0 ? 15 : -15) }} color={B}>
                        {show(vector.x)}
                    </Label>
                )}
                {Math.abs(vector.y) > 0.4 && (
                    <Label at={{ x: to.x + (vector.x >= 0 ? 22 : -22), y: (turn.y + to.y) / 2 }} color={C}>
                        {show(vector.y)}
                    </Label>
                )}
                <PlaneArrow plane={PLANE} from={start} to={tip} color={A} width={3.5} held />
                <Grip plane={PLANE} label="Tip of the arrow" at={tip} color={A} onMove={setTip} />
                <Grip plane={PLANE} label="Start of the arrow, which moves all of it" at={start} color="var(--foreground)" min={{ x: -5, y: -3 }} max={{ x: 6, y: 4.5 }} onMove={(to) => (setStart(to), setTip(add(to, vector)))} />
            </svg>
            <div className="flex flex-wrap gap-2 border-t px-5 py-3.5">
                <Button variant="outline" onClick={() => (setStart({ x: 0, y: 0 }), setTip(vector))}>
                    Start at zero
                </Button>
                <OnOff on={copies} onChange={setCopies}>
                    Show the same vector elsewhere
                </OnOff>
            </div>
            <Readout
                items={[
                    { label: 'Where it starts', value: pair(start), note: 'A point' },
                    { label: 'Where it ends', value: pair(tip), note: 'Another point' },
                    { label: <>The vector, <M>{'\\va'}</M></>, value: <span style={{ color: A }}>{pair(vector)}</span>, note: 'How to go from one to the other' }
                ]}
            />
        </>
    );
}
