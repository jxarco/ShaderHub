import { useCallback } from 'react';
import { useNavigate } from 'react-router';
import { toast } from 'sonner';
import { listProjects, saveProject } from '@/data/local-projects';
import { sameContent, type Project } from '@/format/project';

/** Saves a project in this browser and opens it in the editor. */
export function useOpenProject() {
    const navigate = useNavigate();
    return useCallback(
        (project: Project, { reuse = false } = {}) => {
            // An example opened twice without touching it is still one shader
            const existing = reuse && listProjects().find((other) => sameContent(other, project));
            if (!existing && !saveProject(project)) {
                toast.error('This browser is not letting ShaderHub save anything', { description: 'Allow site data, or free some space, and try again.' });
                return;
            }
            void navigate(`/shader/${(existing || project).id}`);
        },
        [navigate]
    );
}
