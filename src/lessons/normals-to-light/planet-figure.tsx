import { useMemo, useState } from 'react';
import type { Language, Project, Uniform } from '@/format/project';
import { createPass, MESH_VERTEX } from '@/format/templates';
import { useBook } from '../book/context';
import { LiveFigure } from '../book/live-figure';
import { OnOff } from '../book/on-off';
import { OpenFigure } from '../book/open-figure';
import { PLANET, STARS } from './code';

const TERMS = [
    { name: 'showAmbient', label: 'Ambient' },
    { name: 'showDiffuse', label: 'Diffuse' },
    { name: 'showRim', label: 'Rim' }
];

function planet(language: Language): Project {
    const code = { wgsl: MESH_VERTEX.wgsl + PLANET.wgsl, glsl: MESH_VERTEX.glsl + PLANET.glsl };
    const mesh = createPass('mesh', 'Planet', language, { code, model: 'sphere' });
    return { version: 2, id: 'planet', name: 'A planet with three lights', language, passes: [mesh, createPass('image', 'Image', language, { code: STARS, channels: [{ kind: 'pass', passId: mesh.id }] })], updatedAt: 0 };
}

export function PlanetFigure() {
    const { language } = useBook();
    const [on, setOn] = useState([true, true, true]);
    const base = useMemo(() => planet(language), [language]);
    const project = useMemo(() => {
        const uniforms = TERMS.map(({ name }, i): Uniform => ({ name, type: 'float', value: [Number(on[i])], min: 0, max: 1 }));
        return { ...base, passes: base.passes.map((pass) => (pass.type === 'mesh' ? { ...pass, uniforms } : pass)) };
    }, [base, on]);
    return (
        <LiveFigure project={project} label="A planet seen from space, with a blue glow at its edge" className="aspect-[4/3] sm:aspect-[2/1]">
            <div className="flex flex-wrap items-center gap-2 border-t px-4 py-3">
                {TERMS.map(({ label }, i) => (
                    <OnOff key={label} on={on[i]} onChange={(next) => setOn(on.map((old, j) => (j === i ? next : old)))}>
                        {label}
                    </OnOff>
                ))}
                <OpenFigure project={project} />
            </div>
        </LiveFigure>
    );
}
