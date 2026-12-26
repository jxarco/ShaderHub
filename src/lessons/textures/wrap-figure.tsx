import { useMemo, useState } from 'react';
import { Choice } from '../book/choice';
import { Control, Controls } from '../book/control';
import { show } from '../book/plane';
import { Readout } from '../book/text';
import { Screen } from '../car/screen';
import { carPicture, nearest, shadePixels, type Wrap } from './picture';

const [WIDTH, HEIGHT] = [400, 225];
const WRAPS: { value: Wrap; name: string; text: string }[] = [
    { value: 'repeat', name: 'Repeat', text: 'It starts again, like tiles. Only the decimals count' },
    { value: 'clamp', name: 'Clamp', text: 'It stays at the edge, so its last texels are stretched' },
    { value: 'mirror', name: 'Mirror', text: 'It comes back, so its edges always match' }
];

/** What there is outside of an image. */
export function WrapFigure() {
    const picture = useMemo(() => carPicture(120, 90), []);
    const [wrap, setWrap] = useState<Wrap>('repeat');
    const [times, setTimes] = useState(2.6);
    // With the first copy near the middle
    const from = { u: 0.5 - times / 2, v: 0.5 - (times * HEIGHT) / WIDTH / 1.5 };
    const size = { u: times, v: (times * HEIGHT) / WIDTH / 0.75 };
    return (
        <>
            <Screen width={WIDTH} height={HEIGHT} label={`An image and what is around it, with ${wrap}`} paint={(context) => shadePixels(context, (x, y) => nearest(picture, from.u + x * size.u, from.v + y * size.v, wrap))}>
                <svg viewBox={`0 0 ${WIDTH} ${HEIGHT}`} className="pointer-events-none absolute inset-0 size-full">
                    <rect x={(-from.u / size.u) * WIDTH} y={(1 - (1 - from.v) / size.v) * HEIGHT} width={WIDTH / size.u} height={HEIGHT / size.v} fill="none" stroke="#ffffff" strokeWidth={2.5} />
                </svg>
            </Screen>
            <Controls>
                <Choice label="Out of the image" options={WRAPS} value={wrap} onChange={setWrap} />
                <Control name="UVs times" label="UVs times" value={times} text={show(times)} min={1} max={6} step={0.1} onChange={setTimes} />
            </Controls>
            <Readout
                items={[
                    { label: 'u, from left to right', value: `${show(from.u, 2)} to ${show(from.u + size.u, 2)}`, note: 'The white frame goes from 0 to 1' },
                    { label: 'What it does', value: <span className="font-sans text-sm font-normal">{WRAPS.find(({ value }) => value === wrap)!.text}</span> }
                ]}
            />
        </>
    );
}
