import { AudioLines, Blocks, Box, Boxes, Cpu, Globe, Image, Keyboard, Layers, Lock, Monitor, RefreshCw, type LucideIcon } from 'lucide-react';
import { lazy, Suspense, useState, type DragEvent, type ReactNode } from 'react';
import { LanguageToggle } from '@/components/language-toggle';
import { Soon } from '@/components/soon';
import type { Language } from '@/format/project';
import { createProject, TEMPLATES, type TemplateId } from '@/format/templates';
import { useLanguage } from '@/hooks/use-language';
import type { UnityFile } from '@/format/unity/accepted';
import { useOpenProject } from '@/hooks/use-open-project';
import { droppedFiles } from '@/unity/dropped-files';

const ICONS: Record<TemplateId, LucideIcon> = { fullscreen: Monitor, mesh: Box, post: Layers, feedback: RefreshCw };

interface Planned {
    title: string;
    description: string;
    Icon: LucideIcon;
    /** The only language that will have it, when the other one cannot. */
    only?: Language;
}

/** Their place is ready. Move each one to TEMPLATES, or give it an action, when the engine can do it. */
const PLANNED_TEMPLATES: Planned[] = [
    { title: 'Compute', description: 'Particles, simulations and data of your own', Icon: Cpu, only: 'wgsl' },
    { title: 'Sound and video', description: 'A picture that moves with a song or a clip', Icon: AudioLines },
    { title: 'Keyboard', description: 'Something to control with the keys', Icon: Keyboard },
    { title: 'Cubemap', description: 'A sky all around, and models that reflect it', Icon: Globe }
];
const PLANNED_IMPORTS: Planned[] = [
    { title: '3D model', description: 'A .glb or .gltf file for a Mesh pass', Icon: Boxes },
    { title: 'Your images', description: 'Pictures to read in a channel', Icon: Image }
];

// Its translator is big, and only who imports needs it
const UnityImport = lazy(() => import('@/unity/unity-import').then(({ UnityImport }) => ({ default: UnityImport })));

const CARD = 'flex h-full w-full items-start gap-3.5 rounded-xl border p-4.5 text-left';
const ACTION = 'bg-card transition-colors outline-none hover:bg-secondary focus-visible:ring-3 focus-visible:ring-ring/50';

export function NewPage() {
    const { language, setLanguage } = useLanguage();
    const open = useOpenProject();
    /** The files to import, or null while there is nothing to import. */
    const [importing, setImporting] = useState<UnityFile[] | null>(null);

    const drop = (event: DragEvent) => {
        if (!event.dataTransfer.types.includes('Files')) return;
        event.preventDefault();
        void droppedFiles(event.dataTransfer).then(setImporting);
    };

    return (
        <main onDragOver={(event) => event.dataTransfer.types.includes('Files') && event.preventDefault()} onDrop={drop} className="mx-auto flex max-w-5xl flex-col gap-10 px-4 pt-10 pb-20 sm:px-8">
            <title>New shader - ShaderHub</title>
            <div className="flex flex-wrap items-center justify-between gap-4">
                <h1 className="text-3xl font-semibold tracking-tight">New shader</h1>
                <LanguageToggle language={language} onChange={setLanguage} />
            </div>
            <Group title="Start from a template" columns="sm:grid-cols-2">
                {(Object.keys(TEMPLATES) as TemplateId[]).map((template) => {
                    const { title, description } = TEMPLATES[template];
                    return (
                        <li key={template}>
                            <button
                                type="button"
                                onClick={() => open(createProject(template, language))}
                                className={`${CARD} ${ACTION}`}
                            >
                                <CardText title={title} description={description} Icon={ICONS[template]} />
                            </button>
                        </li>
                    );
                })}
                {PLANNED_TEMPLATES.map((planned) => (
                    <PlannedCard key={planned.title} planned={planned} language={language} />
                ))}
            </Group>
            <Group title="Import" columns="sm:grid-cols-2 lg:grid-cols-3">
                <li>
                    <button type="button" onClick={() => setImporting([])} className={`${CARD} ${ACTION}`}>
                        <CardText title="Unity Shader Graph" description="A .shadergraph file, or a whole package" Icon={Blocks} />
                    </button>
                </li>
                {PLANNED_IMPORTS.map((planned) => (
                    <PlannedCard key={planned.title} planned={planned} language={language} />
                ))}
            </Group>
            {importing && (
                <Suspense>
                    <UnityImport language={language} initial={importing} onClose={() => setImporting(null)} />
                </Suspense>
            )}
        </main>
    );
}

function Group({ title, columns, children }: { title: string; columns: string; children: ReactNode }) {
    return (
        <section>
            <h2 className="mb-4 text-lg font-semibold tracking-tight">{title}</h2>
            <ul className={`grid gap-3 ${columns}`}>{children}</ul>
        </section>
    );
}

const ONLY: Record<Language, string> = { wgsl: 'Only in WGSL', glsl: 'Only in GLSL' };

/** Not a button: there is nothing to press yet. */
function PlannedCard({ planned: { title, description, Icon, only }, language }: { planned: Planned; language: Language }) {
    return (
        <li className={`${CARD} border-dashed text-muted-foreground`}>
            <CardText title={title} description={description} Icon={Icon} note={only && only !== language ? ONLY[only] : undefined} />
            <Soon className="ml-auto flex items-center gap-1.5">
                <Lock aria-hidden className="size-3" />
            </Soon>
        </li>
    );
}

function CardText({ title, description, note, Icon }: { title: string; description: string; note?: string; Icon: LucideIcon }) {
    return (
        <>
            <Icon aria-hidden className="mt-0.5 size-5 shrink-0" />
            <span className="min-w-0">
                <span className="block font-medium">{title}</span>
                <span className="block text-sm text-muted-foreground">{description}</span>
                {note && <span className="mt-1 block text-sm font-medium text-muted-foreground">{note}</span>}
            </span>
        </>
    );
}
