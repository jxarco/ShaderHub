import { parseProject, type Project } from '@/format/project';

/** Projects saved in this browser. Nothing here talks to a server. */

const PROJECT_PREFIX = 'shaderhub:project:';
const THUMBNAIL_PREFIX = 'shaderhub:thumbnail:';

export function loadProject(id: string): Project | null {
    try {
        const text = localStorage.getItem(PROJECT_PREFIX + id);
        return text ? parseProject(JSON.parse(text)) : null;
    } catch {
        return null;
    }
}

/** Returns false when the browser refuses to store it (private mode, quota). */
export function saveProject(project: Project): boolean {
    try {
        localStorage.setItem(PROJECT_PREFIX + project.id, JSON.stringify(project));
        return true;
    } catch {
        return false;
    }
}

export function deleteProject(id: string) {
    localStorage.removeItem(PROJECT_PREFIX + id);
    localStorage.removeItem(THUMBNAIL_PREFIX + id);
}

export function saveThumbnail(id: string, dataUrl: string) {
    try {
        localStorage.setItem(THUMBNAIL_PREFIX + id, dataUrl);
    } catch {
        // A missing thumbnail is not worth interrupting anyone
    }
}

export function loadThumbnail(id: string): string | null {
    try {
        return localStorage.getItem(THUMBNAIL_PREFIX + id);
    } catch {
        return null;
    }
}

export function listProjects(): Project[] {
    try {
        return Object.keys(localStorage)
            .filter((key) => key.startsWith(PROJECT_PREFIX))
            .map((key) => loadProject(key.slice(PROJECT_PREFIX.length)))
            .filter((project) => project !== null)
            .sort((a, b) => b.updatedAt - a.updatedAt);
    } catch {
        return [];
    }
}
