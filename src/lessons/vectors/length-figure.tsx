import { useState } from 'react';
import { Button } from '@/components/ui/button';
import { A, B, C, Label } from '../book/handle';
import { Grid, Grip, lengthOf, place, PlaneArrow, show, type Plane, type Vec2 } from '../book/plane';
import { M, Readout } from '../book/text';

const PLANE: Plane = { width: 480, height: 316, unit: 35, origin: { x: 100, y: 158 } };

/** The theorem of Pythagoras with its two squares. */
export function LengthFigure() {
    const [tip, setTip] = useState<Vec2>({ x: 4, y: 2 });
    const [from, corner, to] = [{ x: 0, y: 0 }, { x: tip.x, y: 0 }, tip].map((point) => place(PLANE, point));
    const [wide, tall] = [tip.x * PLANE.unit, tip.y * PLANE.unit];

    return (
        <>
            <svg viewBox={`0 0 ${PLANE.width} ${PLANE.height}`} className="block w-full border-t">
                <Grid plane={PLANE} numbers={false} />
                <rect x={from.x} y={from.y} width={wide} height={wide} fill={B} fillOpacity={0.2} stroke={B} strokeWidth={1.5} />
                <rect x={corner.x} y={to.y} width={tall} height={tall} fill={C} fillOpacity={0.2} stroke={C} strokeWidth={1.5} />
                <Label at={{ x: from.x + wide / 2, y: from.y + wide / 2 }} color={B}>{`${show(tip.x)}² = ${show(tip.x ** 2, 2)}`}</Label>
                <Label at={{ x: corner.x + tall / 2, y: corner.y - tall / 2 }} color={C}>{tall > 70 ? `${show(tip.y)}² = ${show(tip.y ** 2, 2)}` : show(tip.y ** 2, 2)}</Label>
                <PlaneArrow plane={PLANE} to={tip} color={A} width={4} held name="a" />
                <Grip plane={PLANE} label="Tip of the arrow" at={tip} color={A} min={{ x: 0.5, y: 0.5 }} max={{ x: 4, y: 4 }} onMove={setTip} />
            </svg>
            <div className="flex flex-wrap items-center gap-x-6 gap-y-3 border-t px-5 py-3.5">
                <M>{`\\lvert \\va \\rvert = \\sqrt{${show(tip.x)}^2 + ${show(tip.y)}^2} = \\sqrt{${show(tip.x ** 2 + tip.y ** 2, 2)}} = ${show(lengthOf(tip), 2)}`}</M>
                <div className="flex gap-2 sm:ml-auto">
                    <Button variant="outline" onClick={() => setTip({ x: 4, y: 3 })}>
                        4 and 3
                    </Button>
                    <Button variant="outline" onClick={() => setTip({ x: 1, y: 1 })}>
                        1 and 1
                    </Button>
                </div>
            </div>
            <Readout
                items={[
                    { label: 'Both squares together', value: show(tip.x ** 2 + tip.y ** 2, 2) },
                    { label: <>Length, <M>{'\\lvert \\va \\rvert'}</M></>, value: <span style={{ color: A }}>{show(lengthOf(tip), 2)}</span>, note: 'The side of a square with that area' },
                    { label: 'Walking along the streets', value: show(tip.x + tip.y, 2), note: 'First one side, then the other' }
                ]}
            />
        </>
    );
}
