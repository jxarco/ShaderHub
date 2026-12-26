import { useMemo, useState } from 'react';
import { createId, type Project, type Uniform } from '@/format/project';
import { createPass } from '@/format/templates';
import { useBook } from '../book/context';
import { Control, Controls } from '../book/control';
import { LiveFigure } from '../book/live-figure';
import { OpenFigure } from '../book/open-figure';
import { show } from '../book/plane';
import { CANDY } from './code';

const CONTROLS = [
    { name: 'count', label: 'Stripes', min: 1, max: 30, step: 1, digits: 0 },
    { name: 'twist', label: 'Twist', min: -8, max: 8, step: 1, digits: 0 },
    { name: 'width', label: 'Width', min: 0, max: 1, step: 0.01, digits: 2 },
    { name: 'softness', label: 'Softness', min: 0, max: 0.6, step: 0.01, digits: 2 }
];

export function CandyFigure() {
    const { language } = useBook();
    const [values, setValues] = useState([12, 2, 0.5, 0]);
    const pass = useMemo(() => createPass('mesh', 'Mesh', language, { code: CANDY, model: 'torus' }), [language]);
    const project = useMemo<Project>(() => {
        const uniforms = CONTROLS.map(({ name, min, max, step }, i): Uniform => ({ name, type: 'float', value: [values[i]], min, max, step }));
        return { version: 2, id: createId(), name: 'Candy torus', language, passes: [{ ...pass, uniforms }], updatedAt: 0 };
    }, [pass, language, values]);
    return (
        <LiveFigure project={project} label="A torus with candy stripes" className="aspect-[4/3] sm:aspect-[2/1]">
            <Controls>
                {CONTROLS.map(({ name, label, min, max, step, digits }, i) => (
                    <Control key={name} name={label} label={label} value={values[i]} text={show(values[i], digits)} min={min} max={max} step={step} onChange={(to) => setValues(values.map((old, j) => (j === i ? to : old)))} />
                ))}
                <OpenFigure project={project} />
            </Controls>
        </LiveFigure>
    );
}
