import { useMemo, useState } from 'react';
import { createId, type Project, type Uniform } from '@/format/project';
import { createPass } from '@/format/templates';
import { useBook } from '../book/context';
import { Control, Controls } from '../book/control';
import { LiveFigure } from '../book/live-figure';
import { OnOff } from '../book/on-off';
import { OpenFigure } from '../book/open-figure';
import { show } from '../book/plane';
import { METAL, OLD_PAINT } from './code';

export function OldPaintFigure() {
    const { language } = useBook();
    const [wear, setWear] = useState(0.45);
    const [tiles, setTiles] = useState(3);
    const [on, setOn] = useState([true, true]);
    const pass = useMemo(() => createPass('mesh', 'Mesh', language, { code: OLD_PAINT, model: 'sphere', channels: METAL }), [language]);
    const project = useMemo<Project>(() => {
        const uniform = (name: string, value: number, max: number): Uniform => ({ name, type: 'float', value: [value], min: 0, max });
        const uniforms = [uniform('wear', wear, 1), uniform('tiles', tiles, 10), uniform('showImage', Number(on[0]), 1), uniform('showNoise', Number(on[1]), 1)];
        return { version: 2, id: createId(), name: 'Old paint', language, passes: [{ ...pass, uniforms }], updatedAt: 0 };
    }, [pass, language, wear, tiles, on]);
    return (
        <LiveFigure project={project} label="A metal ball whose orange paint is coming off" className="aspect-[4/3] sm:aspect-[2/1]">
            <Controls>
                <Control name="Wear" label="Wear" value={wear} text={show(wear, 2)} min={0.1} max={0.9} step={0.01} onChange={setWear} />
                <Control name="Tiles" label="Tiles" value={tiles} text={show(tiles, 0)} min={1} max={10} step={1} onChange={setTiles} />
                <div className="flex w-full flex-wrap items-center gap-2">
                    {['The photo of rust', 'The noise'].map((label, i) => (
                        <OnOff key={label} on={on[i]} onChange={(next) => setOn(on.map((old, j) => (j === i ? next : old)))}>
                            {label}
                        </OnOff>
                    ))}
                    <OpenFigure project={project} />
                </div>
            </Controls>
        </LiveFigure>
    );
}
