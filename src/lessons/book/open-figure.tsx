import { ExternalLink } from 'lucide-react';
import { Button } from '@/components/ui/button';
import { createId, type Project } from '@/format/project';
import { useOpenProject } from '@/hooks/use-open-project';

/** Takes the shader of a figure to the editor, at the end of its row. */
export function OpenFigure({ project }: { project: Project }) {
    const open = useOpenProject();
    return (
        <Button variant="ghost" className="ml-auto text-muted-foreground" onClick={() => open({ ...project, id: createId(), updatedAt: Date.now() }, { reuse: true })}>
            Open in editor <ExternalLink />
        </Button>
    );
}
