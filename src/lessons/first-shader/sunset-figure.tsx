import { useMemo, useState } from 'react';
import { createId, type Project, type Uniform } from '@/format/project';
import { createPass } from '@/format/templates';
import { useBook } from '../book/context';
import { LiveFigure } from '../book/live-figure';
import { OnOff } from '../book/on-off';
import { OpenFigure } from '../book/open-figure';
import { SUNSET } from './code';

const PARTS = [
    { name: 'showSky', label: 'Sky' },
    { name: 'showSun', label: 'Sun' },
    { name: 'showSea', label: 'Sea' },
    { name: 'showTime', label: 'Time' }
];

export function SunsetFigure() {
    const { language } = useBook();
    const [on, setOn] = useState([true, true, true, true]);
    const pass = useMemo(() => createPass('image', 'Image', language, { code: SUNSET }), [language]);
    const project = useMemo<Project>(() => {
        const uniforms = PARTS.map(({ name }, i): Uniform => ({ name, type: 'float', value: [Number(on[i])], min: 0, max: 1 }));
        return { version: 2, id: createId(), name: 'Sunset', language, passes: [{ ...pass, uniforms }], updatedAt: 0 };
    }, [pass, language, on]);
    return (
        <LiveFigure project={project} label="A sun that goes down over the sea" className="aspect-[4/3] sm:aspect-[2/1]">
            <div className="flex flex-wrap items-center gap-2 border-t px-4 py-3">
                {PARTS.map(({ label }, i) => (
                    <OnOff key={label} on={on[i]} onChange={(next) => setOn(on.map((old, j) => (j === i ? next : old)))}>
                        {label}
                    </OnOff>
                ))}
                <OpenFigure project={project} />
            </div>
        </LiveFigure>
    );
}
