import { Trash2 } from 'lucide-react';
import { useEffect, useState } from 'react';
import { Link } from 'react-router';
import { toast } from 'sonner';
import { LivePicture } from '@/components/live-picture';
import { GRID } from '@/components/shader-grid';
import { Button } from '@/components/ui/button';
import { deleteProject, listProjects, loadThumbnail, saveProject, saveThumbnail } from '@/data/local-projects';
import type { Project } from '@/format/project';
import { useLivePreview } from '@/hooks/use-live-preview';

/** How many to show before asking for all of them. */
const FIRST = 4;

/** What is only in this browser: shaders that are in no account, and changes that were not saved in it. Nothing at all when there are none. */
export function LocalShaders({ title = 'On this device', className }: { title?: string; className?: string }) {
    const [projects, setProjects] = useState(listProjects);
    const [all, setAll] = useState(false);
    // The editor saves its last changes as it closes, just after this first renders
    useEffect(() => setProjects(listProjects()), []);

    const remove = (project: Project) => {
        const thumbnail = loadThumbnail(project.id);
        deleteProject(project.id);
        setProjects(listProjects());
        toast(project.base ? `Changes in ${project.name} discarded` : `${project.name || 'Untitled shader'} deleted`, {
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

    if (!projects.length) return null;
    return (
        <section className={className}>
            <div className="mb-5 flex items-baseline justify-between gap-4">
                <h2 className="text-xl font-semibold tracking-tight">{title}</h2>
                {projects.length > FIRST && (
                    <button type="button" aria-expanded={all} className="text-sm text-muted-foreground underline underline-offset-4 hover:text-foreground" onClick={() => setAll(!all)}>
                        {all ? 'Show fewer' : `Show all ${projects.length}`}
                    </button>
                )}
            </div>
            <ul className={GRID}>
                {(all ? projects : projects.slice(0, FIRST)).map((project) => (
                    <ProjectCard key={project.id} project={project} onDelete={() => remove(project)} />
                ))}
            </ul>
        </section>
    );
}

function ProjectCard({ project, onDelete }: { project: Project; onDelete: () => void }) {
    const thumbnail = loadThumbnail(project.id);
    const { active, handlers } = useLivePreview();
    const name = project.name || 'Untitled shader';
    return (
        <li className="flex flex-col gap-2.5" {...handlers}>
            <Link to={`/shader/${project.id}`} className="rounded-xl outline-none focus-visible:ring-3 focus-visible:ring-ring/50" aria-label={`Open ${name}`}>
                <LivePicture picture={thumbnail} active={active} load={() => project} />
            </Link>
            <div className="flex items-center gap-2">
                <div className="min-w-0 flex-1">
                    <p className="truncate font-medium">{name}</p>
                    <p className="text-sm text-muted-foreground">{project.base ? 'Unsaved changes' : new Date(project.updatedAt).toLocaleDateString('en', { dateStyle: 'medium' })}</p>
                </div>
                <span className="rounded-md border px-1.5 py-0.5 font-mono text-xs text-muted-foreground uppercase">{project.language}</span>
                <Button variant="ghost" size="icon" aria-label={project.base ? `Discard the changes in ${name}` : `Delete ${name}`} onClick={onDelete}>
                    <Trash2 />
                </Button>
            </div>
        </li>
    );
}
