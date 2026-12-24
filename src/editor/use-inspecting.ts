import { useCallback, useEffect, useState } from 'react';
import type { InspectTarget } from '@/engine/inspect';

/** Whether a code editor is inspecting, and what. Escape stops it. */
export function useInspecting() {
    const [inspecting, setInspecting] = useState(false);
    const [target, setTarget] = useState<InspectTarget | null>(null);
    const toggle = useCallback((on?: boolean) => setInspecting((current) => on ?? !current), []);

    // The target belongs to one visit: starting again waits for a new one
    useEffect(() => {
        if (!inspecting) return;
        const stop = (event: KeyboardEvent) => {
            // The editor and the menus use Escape first
            if (event.key === 'Escape' && !event.defaultPrevented) setInspecting(false);
        };
        window.addEventListener('keydown', stop);
        return () => {
            window.removeEventListener('keydown', stop);
            setTarget(null);
        };
    }, [inspecting]);

    return { inspecting, toggle, target, setTarget };
}
