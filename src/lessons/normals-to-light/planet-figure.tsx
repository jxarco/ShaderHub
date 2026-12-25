import { ExternalLink } from 'lucide-react';
import { useMemo, useState } from 'react';
import { Button } from '@/components/ui/button';
import { Toggle } from '@/components/ui/toggle';
import { createId, type Language, type Project, type Uniform } from '@/format/project';
import { createPass, MESH_VERTEX } from '@/format/templates';
import { useOpenProject } from '@/hooks/use-open-project';
import { useBook } from '../book/context';
import { LiveFigure } from '../book/live-figure';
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
    const open = useOpenProject();
    const base = useMemo(() => planet(language), [language]);
    const project = useMemo(() => {
        const uniforms = TERMS.map(({ name }, i): Uniform => ({ name, type: 'float', value: [Number(on[i])], min: 0, max: 1 }));
        return { ...base, passes: base.passes.map((pass) => (pass.type === 'mesh' ? { ...pass, uniforms } : pass)) };
    }, [base, on]);
    return (
        <LiveFigure project={project} label="A planet seen from space, with a blue glow at its edge" className="aspect-[4/3] sm:aspect-[2/1]">
            <div className="flex flex-wrap items-center gap-2 border-t px-4 py-3">
                {TERMS.map(({ label }, i) => (
                    <Toggle key={label} variant="outline" pressed={on[i]} onPressedChange={(pressed) => setOn(on.map((old, j) => (j === i ? pressed : old)))} className="data-[state=on]:border-foreground/50">
                        {label}
                    </Toggle>
                ))}
                <Button variant="ghost" className="ml-auto text-muted-foreground" onClick={() => open({ ...project, id: createId(), updatedAt: Date.now() }, { reuse: true })}>
                    Open in editor <ExternalLink />
                </Button>
            </div>
        </LiveFigure>
    );
}
