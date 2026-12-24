import { Box, Layers, Monitor, RefreshCw, Trash2, type LucideIcon } from 'lucide-react';
import { useEffect, useState } from 'react';
import { Link, useNavigate } from 'react-router';
import { toast } from 'sonner';
import { ThemeToggle } from '@/components/theme-toggle';
import { Button } from '@/components/ui/button';
import { ToggleGroup, ToggleGroupItem } from '@/components/ui/toggle-group';
import { deleteProject, listProjects, loadThumbnail, saveProject, saveThumbnail } from '@/data/local-projects';
import type { Language, Project } from '@/format/project';
import { createProject, TEMPLATES, type TemplateId } from '@/format/templates';

const ICONS: Record<TemplateId, LucideIcon> = { fullscreen: Monitor, mesh: Box, post: Layers, feedback: RefreshCw };

export function StartPage() {
    const navigate = useNavigate();
    const [language, setLanguage] = useState<Language>(() => ('gpu' in navigator ? 'wgsl' : 'glsl'));
    const [projects, setProjects] = useState(listProjects);
    // The editor saves its last changes as it closes, just after this page first renders
    useEffect(() => setProjects(listProjects()), []);

    const start = (template: TemplateId) => {
        const project = createProject(template, language);
        if (!saveProject(project)) {
            toast.error('This browser is not letting ShaderHub save anything', { description: 'Allow site data, or free some space, and try again.' });
            return;
        }
        void navigate(`/shader/${project.id}`);
    };

    const remove = (project: Project) => {
        const thumbnail = loadThumbnail(project.id);
        deleteProject(project.id);
        setProjects(listProjects());
        toast(`${project.name || 'Untitled shader'} deleted`, {
            action: {
                label: 'Undo',
                onClick: () => {
                    saveProject(project);
                    if (thumbnail) saveThumbnail(project.id, thumbnail);
                    setProjects(listProjects());
                }
            }
        });
    };

    return (
        <>
            <title>ShaderHub</title>
            <header className="flex items-center justify-between border-b px-4 py-2.5 sm:px-8">
                <span className="flex items-center gap-2.5 font-semibold">
                    <img src="/favicon.png" alt="" className="size-7" /> ShaderHub
                </span>
                <ThemeToggle />
            </header>
            <main className="mx-auto flex max-w-5xl flex-col gap-12 px-4 py-10 sm:px-8">
                <section className="flex flex-col gap-6">
                    <div className="flex flex-wrap items-center justify-between gap-4">
                        <h1 className="text-3xl font-semibold tracking-tight">New shader</h1>
                        <ToggleGroup type="single" variant="outline" spacing={0} aria-label="Language" value={language} onValueChange={(value) => value && setLanguage(value as Language)}>
                            <ToggleGroupItem value="wgsl" className="px-3!">WGSL on WebGPU</ToggleGroupItem>
                            <ToggleGroupItem value="glsl" className="px-3!">GLSL on WebGL</ToggleGroupItem>
                        </ToggleGroup>
                    </div>
                    <div className="grid gap-3 sm:grid-cols-2">
                        {(Object.keys(TEMPLATES) as TemplateId[]).map((template) => {
                            const Icon = ICONS[template];
                            const { title, description } = TEMPLATES[template];
                            return (
                                <button
                                    key={template}
                                    type="button"
                                    onClick={() => start(template)}
                                    className="flex items-start gap-3.5 rounded-xl border bg-card p-4.5 text-left transition-colors outline-none hover:bg-secondary focus-visible:ring-3 focus-visible:ring-ring/50"
                                >
                                    <Icon className="mt-0.5 size-5 shrink-0" />
                                    <span>
                                        <span className="block font-medium">{title}</span>
                                        <span className="text-sm text-muted-foreground">{description}</span>
                                    </span>
                                </button>
                            );
                        })}
                    </div>
                </section>
                {projects.length > 0 && (
                    <section className="flex flex-col gap-5">
                        <h2 className="text-xl font-semibold tracking-tight">On this device</h2>
                        <ul className="grid gap-x-5 gap-y-7 sm:grid-cols-2 lg:grid-cols-3">
                            {projects.map((project) => (
                                <ProjectCard key={project.id} project={project} onDelete={() => remove(project)} />
                            ))}
                        </ul>
                    </section>
                )}
            </main>
        </>
    );
}

function ProjectCard({ project, onDelete }: { project: Project; onDelete: () => void }) {
    const thumbnail = loadThumbnail(project.id);
    const name = project.name || 'Untitled shader';
    return (
        <li className="flex flex-col gap-2.5">
            <Link to={`/shader/${project.id}`} className="rounded-xl outline-none focus-visible:ring-3 focus-visible:ring-ring/50" aria-label={`Open ${name}`}>
                {thumbnail ? <img src={thumbnail} alt="" className="aspect-video w-full rounded-xl object-cover" /> : <div className="aspect-video rounded-xl bg-secondary" />}
            </Link>
            <div className="flex items-center gap-2">
                <div className="min-w-0 flex-1">
                    <p className="truncate font-medium">{name}</p>
                    <p className="text-sm text-muted-foreground">{new Date(project.updatedAt).toLocaleDateString('en', { dateStyle: 'medium' })}</p>
                </div>
                <span className="rounded-md border px-1.5 py-0.5 font-mono text-xs text-muted-foreground uppercase">{project.language}</span>
                <Button variant="ghost" size="icon" aria-label={`Delete ${name}`} onClick={onDelete}>
                    <Trash2 />
                </Button>
            </div>
        </li>
    );
}
